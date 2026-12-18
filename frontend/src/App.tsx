import { cloneElement, useEffect, useRef, useState, type PointerEvent, type ReactElement } from 'react'

type ObjectInfo = {
  x: number; y: number; width: number; height: number
  areaPx: number; areaPercent: number; centerX: number; centerY: number
  confidence: number | null; touchesBorder?: boolean; borderContactFraction?: number
}
type Analysis = {
  image: string; maskOverlay: string | null; normalized: string | null; width: number; height: number
  object: ObjectInfo | null; prompt: string; source?: string | null; datasetKey?: string
  demoStartS?: number; episodeIndex?: number; packageName?: string; packageEndS?: number
  placeMode?: PlaceMode | null; followObjectUntilS?: number | null; fixedPlaceFromS?: number | null; searchLimits?: SearchLimits
  segmentedFrames?: string; searchActive?: boolean; searchSequence?: number
  promptBox?: Box | null
  // Searched by the look of the object in the reference frame instead of by text.
  embedding?: boolean; textConfidence?: number | null
  arm?: Arm | null; requires?: { arms: Arm[]; cameras: string[] }
  maskKind?: MaskKind | null; maskKinds?: Partial<Record<MaskKind, number>>
  comparison?: { scaleRatio: number; depthDirection: string; lpips: number | null; distance: number | null; iou: number | null; centerDx: number; centerDy: number; centerDistance: number; objectClipped?: boolean; borderContactFraction?: number; shapeIou?: number | null; uprightShapeIou?: number | null; imageRotationDeg?: number | null; referenceSize?: string; liveSize?: string; resolutionMismatch?: boolean } | null
}
type PlaceMode = 'absolute' | 'relative'
// x0, y0, x1, y1 in pixels of the image
type Box = [number, number, number, number]
// Image a box is drawn on: a new frame (blob) or the current reference (blob null).
type BoxDraft = { url: string; blob: Blob | null; demoStart: number | null; episode: number | null }
// Where the reference comes from; the user picks exactly one of these.
type TrainingSource = 'package' | 'dataset' | 'external'
type MaskKind = 'yoloe' | 'sam2' | 'gazebo'
// Same colours as the masks the backend draws (MASK_COLORS in backend/vision/analysis.py).
const MASK_LABELS: Record<MaskKind, { label: string; color: string }> = {
  yoloe: { label: 'YOLOE', color: '#64d250' },
  sam2: { label: 'SAM 2', color: '#ff9628' },
  gazebo: { label: 'Gazebo', color: '#3caae6' },
}

// A two-arm recording is one dataset; "<name>:left" is the view of one arm.
const baseKey = (key: string) => key.replace(/:(left|right)$/, '')
const armList = (arms: Arm[]) => `${arms.join(' + ')} arm${arms.length > 1 ? 's' : ''}`

function MaskSource({ data }: { data: Analysis | null }) {
  if (!data?.maskKind) return null
  const counts = Object.entries(data.maskKinds ?? {}) as [MaskKind, number][]

  return <div className="mask-source">
    {(counts.length ? counts : [[data.maskKind, 0] as [MaskKind, number]]).map(([kind, count]) =>
      <span key={kind} style={{ color: MASK_LABELS[kind].color }} className={kind === data.maskKind ? 'shown' : ''}>
        {MASK_LABELS[kind].label}{count ? ` ${count}×` : ''}
      </span>)}
  </div>
}
type SearchLimits = { threshold?: number; minIou?: number; maxScaleError?: number; radiusCm?: number; maxRollDeg?: number }
type Arm = 'left' | 'right'
type ActionPackage = { requires?: { arms: Arm[]; cameras: string[] }; name: string; prompt: string; dataset: string; episodeIndex: number; referenceS: number; endS: number; actionCount: number; robotType: string | null }
type DemoInfo = { name: string; fps: number; durationS: number; episodeIndex: number; totalEpisodes: number; videoStartS: number; datasetKey?: string; arm?: Arm | null; movingArms?: Arm[] }
type DemoMatch = DemoInfo & { datasetKey: string }
type SearchResult = YoloeWarning & { matched: boolean; stopReason?: string | null; bestDistance: number | null; bestPositionM: number[]; bestMetrics: Analysis['comparison']; lastPhase: string; trials: number; motionRecoveryRequired?: boolean; trialDetails?: { rollDeg: number | null; phase: string; metrics: Analysis['comparison'] }[] }
type YoloeWarning = { yoloeMissStreak?: number; yoloeMissStreakMax?: number; yoloeConfidence?: number | null; yoloeMissWarningFrames?: number }
type SearchProgress = { active: boolean; sequence: number; analysis: Analysis | null } & YoloeWarning
// Below this YOLOE confidence the prompt probably does not describe the object well.
const LOW_CONFIDENCE = 0.25
// Centroid distance the pose search accepts (center_tolerance in backend/search/staged_search.py).
const CENTER_TOLERANCE = 0.03
// These segment by colour instead of YOLOE.
const GAZEBO_DATASETS = ['gazebo-demo', 'ros-pai-cube']
type SavedConfig = {
  robotMode: 'hardware' | 'gazebo'; robotPort: string; gazeboUrl: string
  datasetKey: string; episodeIndex: number; referenceTime: number; demoEnd: number
  videoSelection: 'dataset' | 'url' | 'local'; videoUrlInput: string
  prompt: string; cameraIndex: number; cameraDevice?: string; cameraEnabled: boolean; threshold: number; minIou: number
  maxScaleError: number; radiusCm: number; maxRollDeg: number; trainingSource?: TrainingSource
}
const CONFIG_KEY = 'oneshot-last-configuration-v1'
function readSavedConfig(): SavedConfig | null {
  try { return JSON.parse(localStorage.getItem(CONFIG_KEY) || 'null') as SavedConfig | null }
  catch { return null }
}
const savedAtStartup = readSavedConfig()

// A failed request; ``stopped`` marks a task the user ended with Stop.
class RequestError extends Error {
  constructor(message: string, readonly status: number, readonly stopped = false) { super(message) }
}

const stoppedByUser = (error: unknown) => error instanceof RequestError && error.stopped

async function readJson(response: Response) {
  const raw = await response.text()
  let body: any = {}
  let parsed = false
  try { body = raw ? JSON.parse(raw) : {}; parsed = true }
  catch { /* FastAPI or the proxy may return plain text for an internal error. */ }
  if (!response.ok) {
    const detail = typeof body?.detail === 'string' ? body.detail : raw.trim().slice(0, 300)
    throw new RequestError(`HTTP ${response.status}: ${detail || 'Request failed'}`, response.status, body?.stopped === true)
  }
  if (!parsed) throw new Error('Server returned no valid JSON response')
  return body
}

async function requestJson(url: string, options: RequestInit = {}, timeoutMs = 10000) {
  const controller = new AbortController()
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs)
  try { return await readJson(await fetch(url, { ...options, signal: controller.signal })) }
  catch (error) {
    if (controller.signal.aborted) throw new Error(`${url}: no response within ${Math.round(timeoutMs / 1000)} s`)
    throw error
  } finally { window.clearTimeout(timeout) }
}

// A control that is blocked says why: as a tooltip, and with ``show`` also as a line below it.
function Gate({ reason, show = false, children }: { reason: string | false | null | undefined; show?: boolean; children: ReactElement<{ disabled?: boolean }> }) {
  const text = reason || ''
  return <span className={`gate${text ? ' blocked' : ''}${show ? ' gate-column' : ''}`} title={text || undefined}>
    {cloneElement(children, { disabled: !!text })}
    {show && text && <small className="gate-reason">{text}</small>}
  </span>
}

// Draw a box around the object with mouse, pen or finger. The SVG uses image pixels
// as its units, so the box is right at any display size.
function BoxEditor({ url, initial, busy, onUse, onCancel }: { url: string; initial: Box | null; busy: boolean; onUse: (box: Box) => void; onCancel: () => void }) {
  const [size, setSize] = useState<{ width: number; height: number } | null>(null)
  const [box, setBox] = useState<Box | null>(initial)
  const start = useRef<{ x: number; y: number } | null>(null)
  const svg = useRef<SVGSVGElement>(null)
  useEffect(() => {
    const image = new Image()
    image.onload = () => setSize({ width: image.naturalWidth, height: image.naturalHeight })
    image.src = url
    return () => { image.onload = null }
  }, [url])
  const point = (e: PointerEvent<SVGSVGElement>) => {
    const matrix = svg.current?.getScreenCTM()
    if (!matrix || !size) return null
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(matrix.inverse())
    return { x: Math.min(Math.max(p.x, 0), size.width), y: Math.min(Math.max(p.y, 0), size.height) }
  }
  // The button is above the image: bring the image into view to draw on.
  useEffect(() => { if (size) svg.current?.nextElementSibling?.scrollIntoView({ behavior: 'smooth', block: 'nearest' }) }, [size])
  const usable = !!box && box[2] - box[0] >= 12 && box[3] - box[1] >= 12
  return <>
    {size && <svg ref={svg} className="box-editor" viewBox={`0 0 ${size.width} ${size.height}`} role="img" aria-label="Draw a box around the object"
      onPointerDown={e => { const p = point(e); if (busy || e.button !== 0 || !p) return; e.currentTarget.setPointerCapture(e.pointerId); start.current = p; setBox(null) }}
      onPointerMove={e => { const p = point(e), from = start.current; if (p && from) setBox([Math.min(from.x, p.x), Math.min(from.y, p.y), Math.max(from.x, p.x), Math.max(from.y, p.y)]) }}
      onPointerUp={() => { start.current = null }} onPointerCancel={() => { start.current = null }}>
      <image href={url} width={size.width} height={size.height} />
      {box && <><path className="box-shade" fillRule="evenodd" d={`M0 0H${size.width}V${size.height}H0ZM${box[0]} ${box[1]}H${box[2]}V${box[3]}H${box[0]}Z`} /><rect className="box-outline" x={box[0]} y={box[1]} width={box[2] - box[0]} height={box[3] - box[1]} /></>}
    </svg>}
    <div className="box-actions">
      <span>{!box ? 'Drag a box tightly around the object' : usable ? 'Drag again to change the box' : 'Box too small'}</span>
      <Gate reason={busy ? 'YOLOE is segmenting' : !usable ? 'Draw a box first' : ''}><button onClick={() => { if (box) onUse(box.map(v => Math.round(v)) as Box) }}>Use this box</button></Gate>
      <button className="ghost" onClick={onCancel}>Cancel</button>
    </div>
  </>
}

// Object size shown small at the bottom edge of the image it belongs to.
function ObjectOverlay({ data }: { data: Analysis | null }) {
  const o = data?.object
  if (!o) return null
  return <div className="object-overlay">
    {data?.promptBox && <span>your box {Math.round(data.promptBox[2] - data.promptBox[0])}×{Math.round(data.promptBox[3] - data.promptBox[1])} px</span>}
    <span>{data?.promptBox ? 'mask' : 'bbox'} {o.width}×{o.height} px</span>
    <span>object {o.areaPx.toLocaleString('en-US')} px²</span>
    <span>{o.areaPercent.toFixed(2)} % of image</span>
  </div>
}

// One of the two marks in the export dialog: type a time or take it from the video.
function MarkField({ number, kind, title, value, placeholder, hint, now, onChange, onRemove, onAutomatic }: {
  number: number; kind: string; title: string; value: number | null; placeholder: string; hint: string; now: number
  onChange: (value: number | null) => void; onRemove?: () => void; onAutomatic?: () => void
}) {
  return <div className={`mark-field ${kind}`}>
    <label><span><b>{number}</b> {title} (s)</span><input type="number" min="0" step="0.1" value={value === null ? '' : Number(value.toFixed(2))} placeholder={placeholder} onChange={e => onChange(e.target.value === '' ? null : Number(e.target.value))} /></label>
    <button type="button" className="ghost" onClick={() => onChange(Number(now.toFixed(2)))}>Set to {now.toFixed(1)} s</button>
    <small>{hint}{onAutomatic && <> · <button type="button" className="link-button" onClick={onAutomatic}>use detected</button></>}{onRemove && <> · <button type="button" className="link-button" onClick={onRemove}>remove</button></>}</small>
  </div>
}

function ReferenceConfidence({ data }: { data: Analysis }) {
  const confidence = data.object?.confidence
  if (confidence == null) return <p className="reference-confidence">Detection: {data.source ?? 'mask'} · no YOLOE confidence</p>
  if (data.embedding) {
    const weakText = data.textConfidence != null && data.textConfidence < LOW_CONFIDENCE
    return <p className={`reference-confidence${confidence < LOW_CONFIDENCE ? ' low' : ''}`}>
      Searched by its look in the reference frame (embedding) · recognized there with <b>{confidence.toFixed(2)}</b>
      {data.textConfidence != null && ` · found by the text "${data.prompt}" with ${data.textConfidence.toFixed(2)}`}
      {weakText && ': check that the mask is on the right object'}
    </p>
  }
  const low = confidence < LOW_CONFIDENCE
  return <p className={`reference-confidence${low ? ' low' : ''}`}>
    Searched by text · YOLOE confidence in the reference frame: <b>{confidence.toFixed(2)}</b> · prompt "{data.prompt}"
    {low ? ` · low: the object will probably often go undetected during the search. Describe it more precisely (e.g. "spray bottle" instead of "spray").` : ' · good'}
  </p>
}

export default function App() {
  const [reference, setReference] = useState<Analysis | null>(null)
  const [live, setLive] = useState<Analysis | null>(null)
  const [refSeg, setRefSeg] = useState(true)
  const [liveSeg, setLiveSeg] = useState(true)
  const [prompt, setPrompt] = useState(savedAtStartup?.prompt ?? 'spray bottle')
  const [activePrompt, setActivePrompt] = useState(savedAtStartup?.prompt ?? 'spray bottle')
  const [images, setImages] = useState<File[]>([])
  const [selectedImage, setSelectedImage] = useState(0)
  const [videoUrl, setVideoUrl] = useState<string | null>(null)
  const [videoName, setVideoName] = useState('')
  const [videoUrlInput, setVideoUrlInput] = useState(savedAtStartup?.videoUrlInput ?? '')
  const [videoSelection, setVideoSelection] = useState<'dataset' | 'url' | 'local'>(savedAtStartup?.videoSelection ?? 'dataset')
  const [urlBusy, setUrlBusy] = useState(false)
  const [showReferencePreview, setShowReferencePreview] = useState(true)
  const [demoInfo, setDemoInfo] = useState<DemoInfo | null>(null)
  const [episodeIndex, setEpisodeIndex] = useState(savedAtStartup?.episodeIndex ?? 0)
  const [isDemoVideo, setIsDemoVideo] = useState(false)
  const [referenceTime, setReferenceTime] = useState(savedAtStartup?.referenceTime ?? 8.67)
  const [selectedDemoStart, setSelectedDemoStart] = useState<number | null>(null)
  const [selectedDemoEpisodeIndex, setSelectedDemoEpisodeIndex] = useState<number | null>(null)
  const [actionCount, setActionCount] = useState<number | null>(null)
  const [demoEnd, setDemoEnd] = useState(savedAtStartup?.demoEnd ?? 35)
  const [robotPort, setRobotPort] = useState(savedAtStartup?.robotPort ?? '')
  const [datasetKey, setDatasetKey] = useState(savedAtStartup?.datasetKey ?? '')
  // Not saved on purpose: after every reload the collision check is on again.
  const [checkCollisions, setCheckCollisions] = useState(true)
  const [datasets, setDatasets] = useState<{ key: string; label: string }[]>([])
  const [robotMode, setRobotMode] = useState<'hardware' | 'gazebo'>(savedAtStartup?.robotMode ?? 'hardware')
  const [gazeboUrl, setGazeboUrl] = useState(savedAtStartup?.gazeboUrl ?? '')
  // Device links of the XLeRobot arms, from the backend's .env.
  const [armPorts, setArmPorts] = useState<Record<string, string>>({})
  const [robotConnected, setRobotConnected] = useState(false)
  const [threshold, setThreshold] = useState(savedAtStartup?.threshold ?? 0.12)
  const [minIou, setMinIou] = useState(savedAtStartup?.minIou ?? 0.8)
  const [maxScaleError, setMaxScaleError] = useState(savedAtStartup?.maxScaleError ?? 0.1)
  const [radiusCm, setRadiusCm] = useState(savedAtStartup?.radiusCm ?? 15)
  const [maxRollDeg, setMaxRollDeg] = useState(savedAtStartup?.maxRollDeg ?? 45)
  const [searchBusy, setSearchBusy] = useState(false)
  const [searchMeasurementCount, setSearchMeasurementCount] = useState(0)
  const [yoloeWarning, setYoloeWarning] = useState<YoloeWarning | null>(null)
  const [segmentationLabel, setSegmentationLabel] = useState('')
  const [packages, setPackages] = useState<ActionPackage[]>([])
  const [packageChoice, setPackageChoice] = useState('')
  const [packagesDir, setPackagesDir] = useState('')
  const [executeBusy, setExecuteBusy] = useState(false)
  const [initialPoseBusy, setInitialPoseBusy] = useState(false)
  const [cubeBusy, setCubeBusy] = useState(false)
  const [reconnectBusy, setReconnectBusy] = useState(false)
  const [reconnectStage, setReconnectStage] = useState('')
  // Connect/Disconnect in progress: what is being waited for ('' = nothing).
  const [connectStage, setConnectStage] = useState('')
  // Backend state, polled: shows a restarted or unreachable backend and tasks started elsewhere.
  const [backendReachable, setBackendReachable] = useState(true)
  const [backendTaskBusy, setBackendTaskBusy] = useState(false)
  const [liveUpdatedAt, setLiveUpdatedAt] = useState<number | null>(null)
  const [now, setNow] = useState(() => Date.now())
  const [searchResult, setSearchResult] = useState<SearchResult | null>(null)
  const [actionMessage, setActionMessage] = useState('')
  const [exportName, setExportName] = useState('')
  const [exportBusy, setExportBusy] = useState(false)
  const [exportMessage, setExportMessage] = useState('')
  const [exportOpen, setExportOpen] = useState(false)
  const [exportEnd, setExportEnd] = useState(0)
  // The two marks between which the arm changes over from the found object to the demo's path.
  // undefined: as detected from the gripper (exportDetected); null: no mark.
  const [exportHeld, setExportHeld] = useState<number | null | undefined>(undefined)
  const [exportFixed, setExportFixed] = useState<number | null | undefined>(undefined)
  const [exportDetected, setExportDetected] = useState<{ held: number | null; fixed: number | null } | null>(null)
  const [exportInfo, setExportInfo] = useState<DemoInfo | null>(null)
  const exportVideoRef = useRef<HTMLVideoElement>(null)
  const exportPlayUntil = useRef<number | null>(null)
  const [exportTime, setExportTime] = useState(0)
  const [trainingSource, setTrainingSource] = useState<TrainingSource>(savedAtStartup?.trainingSource ?? 'package')
  const [videoOrigin, setVideoOrigin] = useState<'dataset' | 'external' | null>(null)
  const [referenceOrigin, setReferenceOrigin] = useState<TrainingSource | null>(null)
  const [robotError, setRobotError] = useState('')
  // Errors of the buttons in the view card, shown there instead of in the connection bar.
  const [taskError, setTaskError] = useState('')
  const [cameraIndex, setCameraIndex] = useState(savedAtStartup?.cameraIndex ?? 0)
  // Named udev link (CAMERA_LINK_PREFIX<name>, e.g. /dev/camera_right); '' means the numeric index.
  const [cameraDevice, setCameraDevice] = useState(savedAtStartup?.cameraDevice ?? '')
  const [cameraLinks, setCameraLinks] = useState<{ name: string; target: string }[]>([])
  const refreshCameraLinks = () => { fetch('/api/camera/devices').then(readJson).then(data => setCameraLinks(data.devices ?? [])).catch(() => setCameraLinks([])) }
  useEffect(refreshCameraLinks, [])
  const [cameraActive, setCameraActive] = useState(false)
  const [smoothPreview, setSmoothPreview] = useState(true)
  const [streamRevision, setStreamRevision] = useState(0)
  const [sourceMode, setSourceMode] = useState<'camera' | 'video'>('camera')
  const [liveVideoUrl, setLiveVideoUrl] = useState<string | null>(null)
  const [liveVideoName, setLiveVideoName] = useState('')
  const [videoBusy, setVideoBusy] = useState(false)
  const [videoAuto, setVideoAuto] = useState(false)
  const [videoPosition, setVideoPosition] = useState(0)
  // What the training frame is waiting for ('' = nothing).
  const [busyLabel, setBusyLabel] = useState('')
  const busy = busyLabel !== ''
  const [error, setError] = useState('')
  const [liveError, setLiveError] = useState('')
  const videoRef = useRef<HTMLVideoElement>(null)
  const liveVideoRef = useRef<HTMLVideoElement>(null)
  const videoPositionRef = useRef(0)
  const videoBusyRef = useRef(false)
  const videoAutoRef = useRef(false)
  const programmaticSeekRef = useRef(false)
  const referenceBlob = useRef<Blob | null>(null)
  // Box that selected the object of the reference (null: selected by text).
  const referenceBox = useRef<Box | null>(null)
  // XLeRobot: connected arms, the arms the loaded dataset or package needs (the one
  // that searches first), and those that move in the chosen part of the action.
  const [connectedArms, setConnectedArms] = useState<Arm[]>([])
  const [neededArms, setNeededArms] = useState<Arm[]>([])
  const [actionArms, setActionArms] = useState<Arm[]>([])
  const [exportArms, setExportArms] = useState<Arm[]>([])
  const [boxDraft, setBoxDraft] = useState<BoxDraft | null>(null)
  const referenceDemoStart = useRef<number | null>(null)
  const referenceEpisodeIndex = useRef<number | null>(null)
  const episodeRequestId = useRef(0)
  const requestInFlight = useRef(false)
  const missingArms = neededArms.filter(arm => !connectedArms.includes(arm))
  // Joint angles of one arm are another pose on the other arm.
  const armMismatch = connectedArms.length && reference?.arm && !connectedArms.includes(reference.arm)
    ? `Needs the ${reference.arm} arm, connected: ${armList(connectedArms)}` : ''
  const missingActionArm = connectedArms.length ? actionArms.find(arm => !connectedArms.includes(arm)) : undefined
  // Preconditions shared by all robot buttons: shown once above them, not under each.
  const railBlock = !robotConnected ? 'Connect the robot first (top of the page).' : armMismatch || ''
  const searchBlock = (sourceMode !== 'camera' ? 'Switch this view to Camera' : '') || (!cameraActive ? 'Connect the camera first' : '')
    || (!reference ? 'Choose a reference first' : '') || (!reference?.object ? 'The reference has no object mask: apply an object description that YOLOE finds' : '')
  const executeBlock = (reference?.object && selectedDemoStart === null ? 'The reference is not from a demonstration, so there is no action to execute' : '')
    || (missingActionArm ? `The action also moves the ${missingActionArm} arm: connect it or end the action earlier` : '')
  // Search outcome in words: which limits the closest view still missed, and why the search stopped.
  const best = searchResult?.bestMetrics
  const searchMisses = !best || searchResult?.matched ? [] : [
    best.objectClipped ? 'object cut off at the image edge' : '',
    best.centerDistance > CENTER_TOLERANCE ? 'position in the image' : '',
    Math.abs(Math.log(best.scaleRatio)) > maxScaleError ? 'size' : '',
    best.lpips != null && best.lpips > threshold ? 'perspective (LPIPS)' : '',
    best.iou != null && best.iou < minIou ? 'mask overlap (IoU)' : '',
  ].filter(Boolean)
  const searchStop = searchResult?.stopReason?.split(' · not met')[0].replace(/ \(.*?\)/g, '') ?? ''
  const yoloeLost = yoloeWarning && (yoloeWarning.yoloeMissStreakMax ?? 0) >= (yoloeWarning.yoloeMissWarningFrames ?? 6)
    ? (searchBusy && (yoloeWarning.yoloeMissStreak ?? 0) >= (yoloeWarning.yoloeMissWarningFrames ?? 6) ? yoloeWarning.yoloeMissStreak : yoloeWarning.yoloeMissStreakMax) ?? 0 : 0
  const robotBusy = searchBusy || executeBusy || initialPoseBusy || cubeBusy || reconnectBusy || connectStage !== ''
  // Why robot controls are blocked right now ('' = they are free).
  const robotBusyReason = searchBusy ? 'A pose search is running'
    : executeBusy ? 'The action is running on the robot'
    : initialPoseBusy ? 'The arm is moving to the reference pose'
    : cubeBusy ? 'The cube is being moved'
    : reconnectBusy ? `Reconnecting: ${reconnectStage || '…'}`
    : connectStage ? connectStage
    : ''

  useEffect(() => {
    refreshPackages()
    fetch('/api/demo/datasets').then(readJson).then((data: { datasets: { key: string; label: string }[] }) => { if (data.datasets.length) { setDatasets(data.datasets); setDatasetKey(current => data.datasets.some(item => item.key === current) ? current : data.datasets[0].key) } }).catch(() => {})
    fetch('/api/status').then(readJson).then(status => { setSegmentationLabel((status.segmentation ?? '') + (status.sam2Fallback === false ? ' · SAM 2 fallback off (no GPU)' : status.sam2Fallback ? ' · SAM 2 fallback on' : '')); if (!savedAtStartup || status.robotConnected) { setCameraIndex(status.cameraIndex); setCameraDevice(status.cameraDevice ?? '') } setRobotConnected(status.robotConnected); if (!savedAtStartup || status.robotConnected) setRobotMode(status.robotMode); setDatasetKey(current => current || status.datasetKey); setRobotPort(current => current || status.defaultFollowerPort); setGazeboUrl(current => current || status.gazeboBridgeUrl); setArmPorts(status.armPorts ?? {}); if (status.robotConnected) { setSourceMode('camera'); setCameraActive(true) } }).catch(() => {})
    fetch('/api/reference').then(readJson).then(async (loaded: Analysis) => {
      setReference(loaded); setShowReferencePreview(true); setPrompt(loaded.prompt); setActivePrompt(loaded.prompt)
      if (loaded.packageName) { applyPackageReference(loaded); setTrainingSource('package'); return }
      setReferenceOrigin(loaded.demoStartS != null ? 'dataset' : 'external'); if (loaded.demoStartS != null) setTrainingSource('dataset')
      const key = loaded.datasetKey ?? ''
      if (loaded.demoStartS != null) { setDatasetKey(key); setSelectedDemoStart(loaded.demoStartS); setSelectedDemoEpisodeIndex(loaded.episodeIndex ?? 0); setReferenceTime(loaded.demoStartS) }
      const info = await readJson(await fetch(`/api/demo/info?dataset_key=${encodeURIComponent(key)}&episode_index=${loaded.episodeIndex ?? 0}`)) as DemoInfo
      setDemoInfo(info); setEpisodeIndex(info.episodeIndex); setNeededArms(armsFor(info))
      if (loaded.demoStartS != null) { setIsDemoVideo(true); setVideoOrigin('dataset'); setVideoUrl(`/api/demo/video?dataset_key=${encodeURIComponent(key)}&episode_index=${info.episodeIndex}`); setVideoName(`${info.name} · Episode ${info.episodeIndex}`); setDemoEnd(key === 'ros-pai-cube' ? Math.min(6, info.durationS) : info.durationS) }
    }).catch(() => { fetch('/api/demo/info?episode_index=0').then(readJson).then((info: DemoInfo) => setDemoInfo(info)).catch(() => {}) })
  }, [])

  useEffect(() => () => { if (videoUrl?.startsWith('blob:')) URL.revokeObjectURL(videoUrl) }, [videoUrl])
  useEffect(() => () => { if (liveVideoUrl) URL.revokeObjectURL(liveVideoUrl) }, [liveVideoUrl])

  useEffect(() => {
    const config: SavedConfig = { robotMode, robotPort, gazeboUrl, datasetKey, episodeIndex,
      referenceTime, demoEnd, videoSelection, videoUrlInput, prompt: activePrompt,
      cameraIndex, cameraDevice, cameraEnabled: cameraActive, threshold, minIou, maxScaleError, radiusCm, maxRollDeg, trainingSource }
    localStorage.setItem(CONFIG_KEY, JSON.stringify(config))
  }, [robotMode, robotPort, gazeboUrl, datasetKey, episodeIndex, referenceTime, demoEnd,
      videoSelection, videoUrlInput, activePrompt, cameraIndex, cameraDevice, cameraActive, threshold, minIou,
      maxScaleError, radiusCm, maxRollDeg, trainingSource])

  useEffect(() => {
    if (selectedDemoStart === null || selectedDemoEpisodeIndex === null || demoEnd <= selectedDemoStart) { setActionCount(null); setActionArms([]); return }
    let cancelled = false
    const timer = window.setTimeout(() => {
      const query = new URLSearchParams({ start_s: String(selectedDemoStart), end_s: String(demoEnd), episode_index: String(selectedDemoEpisodeIndex), dataset_key: reference?.packageName ? reference.datasetKey ?? datasetKey : datasetKey })
      fetch(`/api/demo/actions?${query}`).then(readJson).then(data => { if (!cancelled) { setActionCount(data.count); setActionArms(data.movingArms ?? []) } })
        .catch(() => { if (!cancelled) setActionCount(null) })
    }, 250)
    return () => { cancelled = true; window.clearTimeout(timer) }
  }, [selectedDemoStart, selectedDemoEpisodeIndex, demoEnd, datasetKey, reference?.packageName, reference?.datasetKey])

  // Keep the page in step with the backend: after a backend restart the arm is no
  // longer connected, and a task may run that another client (RoboCrew) started.
  const localRobotOperation = useRef(false)
  localRobotOperation.current = robotBusy
  useEffect(() => {
    let cancelled = false
    let timer: number | undefined
    const poll = async () => {
      try {
        const status = await requestJson('/api/status', { cache: 'no-store' }, 4000) as { robotConnected: boolean; robotTaskBusy: boolean; connectedArms?: Arm[] }
        if (cancelled) return
        setBackendReachable(true)
        setBackendTaskBusy(status.robotTaskBusy)
        setConnectedArms(status.connectedArms ?? [])
        if (!localRobotOperation.current) setRobotConnected(status.robotConnected)
      } catch {
        if (!cancelled) setBackendReachable(false)
      } finally {
        if (!cancelled) { setNow(Date.now()); timer = window.setTimeout(poll, 2000) }
      }
    }
    void poll()
    return () => { cancelled = true; window.clearTimeout(timer) }
  }, [])

  useEffect(() => {
    if (!cameraActive || sourceMode !== 'camera' || robotBusy) return
    let cancelled = false
    let timer: number | undefined
    const poll = async () => {
      if (requestInFlight.current) {
        timer = window.setTimeout(poll, 100)
        return
      }
      const started = performance.now()
      requestInFlight.current = true
      try {
        const query = new URLSearchParams({ segment: String(liveSeg), prompt: activePrompt })
        const response = await fetch(`/api/live-frame?${query}`, { cache: 'no-store' })
        const data = await readJson(response) as Analysis
        // During a search (also one started by RoboCrew) the backend returns its last measurement.
        if (!cancelled) { setLive(data.searchActive && !data.image ? null : data); setLiveError(''); setLiveUpdatedAt(Date.now()) }
      } catch (e) {
        if (!cancelled) setLiveError((e as Error).message)
      } finally {
        requestInFlight.current = false
        if (!cancelled) {
          // A segmented live frame is a full search measurement (several YOLOE frames) and paces itself.
          timer = window.setTimeout(poll, Math.max(0, 250 - (performance.now() - started)))
        }
      }
    }
    void poll()
    return () => { cancelled = true; window.clearTimeout(timer) }
  }, [cameraActive, sourceMode, liveSeg, activePrompt, robotBusy])

  useEffect(() => {
    if (!cameraActive || sourceMode !== 'camera' || !smoothPreview) return
    // The server closes each MJPEG stream after 10 s so development reloads
    // cannot be held open indefinitely. Reconnect before that deadline.
    const timer = window.setInterval(() => setStreamRevision(value => value + 1), 9000)
    return () => window.clearInterval(timer)
  }, [cameraActive, sourceMode, smoothPreview])

  useEffect(() => {
    if (!searchBusy) return
    let cancelled = false
    let timer: number | undefined
    let sequence = 0
    const poll = async () => {
      try {
        const progress = await readJson(await fetch(`/api/robot/search/progress?since=${sequence}`, { cache: 'no-store' })) as SearchProgress
        if (cancelled) return
        setYoloeWarning(progress)
        if (progress.analysis) {
          sequence = progress.sequence
          setSearchMeasurementCount(sequence)
          setLive(progress.analysis)
          setLiveError('')
        }
      } catch (e) {
        if (!cancelled) setLiveError((e as Error).message)
      } finally {
        if (!cancelled) timer = window.setTimeout(poll, 350)
      }
    }
    void poll()
    return () => { cancelled = true; window.clearTimeout(timer) }
  }, [searchBusy])

  const resetVideoAnalysis = () => {
    videoAutoRef.current = false
    setVideoAuto(false)
    setLive(null)
  }

  const chooseLiveVideo = (file: File | undefined) => {
    if (!file) return
    resetVideoAnalysis()
    setLiveVideoUrl(URL.createObjectURL(file))
    setLiveVideoName(file.name)
    videoPositionRef.current = 0
    setVideoPosition(0)
  }

  const videoBlob = async (video: HTMLVideoElement): Promise<Blob> => {
    if (!video.videoWidth) throw new Error('Video is not loaded yet')
    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth; canvas.height = video.videoHeight
    canvas.getContext('2d')!.drawImage(video, 0, 0)
    const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.9))
    if (!blob) throw new Error('Could not read the video frame')
    return blob
  }

  const segmentCurrentVideoFrame = async () => {
    const video = liveVideoRef.current
    if (!video) return
    video.pause()
    resetVideoAnalysis()
    try {
      const blob = await videoBlob(video)
      videoPositionRef.current = video.currentTime
      setVideoPosition(video.currentTime)
      await processVideoFrame(blob)
    } catch (e) { setLiveError((e as Error).message) }
  }

  const processVideoFrame = async (blob: Blob) => {
    if (videoBusyRef.current) return false
    videoBusyRef.current = true
    setVideoBusy(true); setLiveError('')
    try {
      const form = new FormData()
      form.append('file', blob, 'video-frame.jpg')
      form.append('prompt', activePrompt)
      form.append('segment', String(liveSeg))
      const response = await fetch('/api/video-frame', { method: 'POST', body: form })
      const data = await readJson(response) as Analysis
      setLive(data)
      return true
    } catch (e) { setLiveError((e as Error).message); return false }
    finally { videoBusyRef.current = false; setVideoBusy(false) }
  }

  const stepVideo = async (): Promise<boolean> => {
    const video = liveVideoRef.current
    if (!video) return false
    const target = videoPositionRef.current + 1
    if (!Number.isFinite(video.duration) || target >= video.duration) return false
    try {
      await new Promise<void>((resolve, reject) => {
        programmaticSeekRef.current = true
        const timeout = window.setTimeout(() => { video.removeEventListener('seeked', done); programmaticSeekRef.current = false; reject(new Error('Could not seek the video')) }, 5000)
        const done = () => { window.clearTimeout(timeout); programmaticSeekRef.current = false; resolve() }
        video.addEventListener('seeked', done, { once: true })
        video.currentTime = target
      })
      const blob = await videoBlob(video)
      if (!await processVideoFrame(blob)) return false
      videoPositionRef.current = target
      setVideoPosition(target)
      return true
    } catch (e) { setLiveError((e as Error).message); return false }
  }

  const toggleVideoAuto = () => {
    if (videoAutoRef.current) { videoAutoRef.current = false; setVideoAuto(false); return }
    videoAutoRef.current = true; setVideoAuto(true)
    void (async () => {
      while (videoAutoRef.current && await stepVideo()) { /* one video second per processed frame */ }
      videoAutoRef.current = false; setVideoAuto(false)
    })()
  }

  const submitReference = async (blob: Blob, segment: boolean, objectPrompt = activePrompt, demoStart: number | null = referenceDemoStart.current, demoEpisode: number | null = referenceEpisodeIndex.current, box: Box | null = null) => {
    setBusyLabel(segment ? `Segmenting the reference frame with YOLOE (${box ? 'drawn box' : `"${objectPrompt}"`}) …` : 'Loading the reference frame …'); setError('')
    try {
      const form = new FormData()
      form.append('file', blob, 'reference.png')
      form.append('segment', String(segment))
      form.append('prompt', objectPrompt)
      if (box) form.append('box', JSON.stringify(box))
      if (demoStart !== null && segment) {
        form.append('datasetKey', datasetKey)
        form.append('demoStartS', String(demoStart))
        form.append('episodeIndex', String(demoEpisode ?? 0))
      }
      const response = await fetch('/api/reference', { method: 'POST', body: form })
      const accepted = await readJson(response) as Analysis
      // Only an accepted frame replaces the reference; a rejected one leaves it as it was.
      referenceBlob.current = blob
      referenceBox.current = box
      referenceDemoStart.current = demoStart
      referenceEpisodeIndex.current = demoEpisode
      setReference(accepted); setActionMessage('')
      setSelectedDemoStart(demoStart !== null && segment ? demoStart : null)
      setSelectedDemoEpisodeIndex(demoStart !== null && segment ? demoEpisode ?? 0 : null)
      setSearchResult(null)
      return true
    } catch (e) {
      setError((e as Error).message); return false
    }
    finally { setBusyLabel('') }
  }

  // A dataset frame as reference can be exported; suggest "<recording>_<arm>" as package name.
  const exportableReference = !!reference?.datasetKey && !reference.packageName && selectedDemoStart !== null
    && datasets.some(item => item.key === baseKey(reference.datasetKey!))
  useEffect(() => {
    if (!exportableReference || !reference?.datasetKey) return
    setExportName(baseKey(reference.datasetKey).split('/').pop()!.replace(/_\d{8}_\d{6}$/, ''))
    setExportMessage('')
  }, [exportableReference, reference?.datasetKey])

  // Arms the package will need: those that move between the reference and the chosen end.
  useEffect(() => {
    if (!exportOpen || !reference?.datasetKey || selectedDemoStart === null || exportEnd <= selectedDemoStart) return
    let cancelled = false
    const timer = window.setTimeout(() => {
      const query = new URLSearchParams({ start_s: String(selectedDemoStart), end_s: String(exportEnd), episode_index: String(selectedDemoEpisodeIndex ?? 0), dataset_key: reference.datasetKey! })
      fetch(`/api/demo/actions?${query}`).then(readJson).then(data => { if (!cancelled) { setExportArms(data.movingArms ?? []); setExportDetected({ held: data.followObjectUntilS ?? null, fixed: data.fixedPlaceFromS ?? null }) } }).catch(() => { if (!cancelled) { setExportArms([]); setExportDetected({ held: null, fixed: null }) } })
    }, 200)
    return () => { cancelled = true; window.clearTimeout(timer) }
  }, [exportOpen, exportEnd, selectedDemoStart, selectedDemoEpisodeIndex, reference?.datasetKey])

  const openExportReview = async () => {
    if (!reference?.datasetKey || selectedDemoStart === null) return
    setExportMessage(''); setError('')
    try {
      const query = new URLSearchParams({ dataset_key: reference.datasetKey, episode_index: String(selectedDemoEpisodeIndex ?? 0) })
      const info = await readJson(await fetch(`/api/demo/info?${query}`)) as DemoInfo
      setExportInfo(info)
      setExportEnd(Math.min(Math.max(demoEnd, selectedDemoStart + 0.1), info.durationS))
      setExportTime(selectedDemoStart)
      setExportHeld(undefined); setExportFixed(undefined); setExportDetected(null)
      setExportOpen(true)
    } catch (e) { setError((e as Error).message) }
  }

  // Episode time of the export video (several episodes can share one video file).
  const exportSeek = (t: number, play = false, until: number | null = null) => {
    const video = exportVideoRef.current
    if (!video || !exportInfo) return
    exportPlayUntil.current = until
    video.currentTime = exportInfo.videoStartS + t
    if (play) void video.play(); else video.pause()
  }

  const heldMark = exportHeld === undefined ? exportDetected?.held ?? null : exportHeld
  const fixedMark = exportFixed === undefined ? exportDetected?.fixed ?? null : exportFixed
  const marksProblem = !exportDetected ? 'Reading the gripper from the demo …'
    : fixedMark === null ? ''
    : heldMark === null ? 'Set mark 1 too: when the object is held'
    : selectedDemoStart !== null && heldMark < selectedDemoStart ? 'Mark 1 must be after the reference frame'
    : heldMark >= fixedMark ? 'Mark 2 must be after mark 1'
    : fixedMark > exportEnd ? 'Mark 2 must be before the end of the action' : ''

  const exportPackage = async (overwrite = false) => {
    setExportBusy(true); setExportMessage(''); setError('')
    try {
      const response = await fetch('/api/action-packages/export', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: exportName.trim(), end_s: exportEnd, place_mode: fixedMark === null ? 'relative' : 'absolute',
          follow_object_until_s: fixedMark === null ? null : heldMark, fixed_place_from_s: fixedMark,
          threshold, min_iou: minIou, max_scale_error: maxScaleError, radius_cm: radiusCm, max_roll_deg: maxRollDeg, overwrite,
        }),
      })
      if (response.status === 409 && !overwrite) {
        const detail = (await response.json().catch(() => ({}))).detail ?? ''
        if (String(detail).includes('already exists') && window.confirm(`Action package "${exportName}" already exists. Overwrite?`)) return await exportPackage(true)
        throw new Error(String(detail))
      }
      const saved = await readJson(response) as ActionPackage
      setExportMessage(`Exported: ${saved.name} · ${saved.actionCount} actions (${saved.referenceS.toFixed(1)}–${saved.endS.toFixed(1)} s)`)
      refreshPackages()
      setPackageChoice(saved.name)
      setExportOpen(false)
    } catch (e) { setError((e as Error).message) }
    finally { setExportBusy(false) }
  }

  function refreshPackages() {
    fetch('/api/action-packages').then(readJson).then((data: { directory: string; packages: ActionPackage[] }) => {
      setPackages(data.packages); setPackagesDir(data.directory)
      setPackageChoice(current => current || data.packages[0]?.name || '')
    }).catch(() => {})
  }

  function applyPackageReference(loaded: Analysis) {
    setReference(loaded); setReferenceOrigin('package'); setShowReferencePreview(true); setPrompt(loaded.prompt); setActivePrompt(loaded.prompt)
    setSelectedDemoStart(loaded.demoStartS ?? null); setSelectedDemoEpisodeIndex(loaded.episodeIndex ?? 0)
    setReferenceTime(loaded.demoStartS ?? 0)
    if (loaded.packageEndS != null) setDemoEnd(loaded.packageEndS)
    if (loaded.packageName) setPackageChoice(loaded.packageName)
    setNeededArms(loaded.requires?.arms ?? [])
  }

  const loadPackage = async () => {
    if (!packageChoice) return
    setBusyLabel(`Loading action package "${packageChoice}" …`); setError(''); setSearchResult(null); setActionMessage('')
    try {
      const loaded = await requestJson(`/api/action-packages/${encodeURIComponent(packageChoice)}/load`, { method: 'POST' }) as Analysis
      applyPackageReference(loaded)
      // Search limits stored in the package replace the current values (still editable afterwards).
      const limits = loaded.searchLimits ?? {}
      if (limits.threshold != null) setThreshold(limits.threshold)
      if (limits.minIou != null) setMinIou(limits.minIou)
      if (limits.maxScaleError != null) setMaxScaleError(limits.maxScaleError)
      if (limits.radiusCm != null) setRadiusCm(limits.radiusCm)
      if (limits.maxRollDeg != null) setMaxRollDeg(limits.maxRollDeg)
      setBusyLabel('')
      await connectArms(loaded.requires?.arms ?? [], loaded.requires?.cameras[0])
    } catch (e) { setError((e as Error).message) }
    finally { setBusyLabel('') }
  }

  const chooseImages = (files: FileList | null) => {
    if (!files?.length) return
    const selected = Array.from(files).filter(file => file.type.startsWith('image/'))
    if (!selected.length) return
    setVideoUrl(null); setVideoName('')
    setVideoSelection('local')
    setShowReferencePreview(true)
    setIsDemoVideo(false); setSelectedDemoStart(null); setSelectedDemoEpisodeIndex(null); referenceDemoStart.current = null; referenceEpisodeIndex.current = null
    setImages(selected); setSelectedImage(0); setReferenceOrigin('external'); setVideoOrigin(null)
    void submitReference(selected[0], refSeg, activePrompt, null, null)
  }

  const activateExternalVideo = (url: string, name: string, matches: DemoMatch[] = []) => {
    const match = matches.find(item => item.datasetKey === datasetKey && item.episodeIndex === episodeIndex) ?? matches[0]
    setImages([])
    setReference(null); setShowReferencePreview(false)
    referenceBlob.current = null
    setIsDemoVideo(!!match); setSelectedDemoStart(null); setSelectedDemoEpisodeIndex(null); referenceDemoStart.current = null; referenceEpisodeIndex.current = null
    if (match) {
      setDatasetKey(match.datasetKey); setDemoInfo(match); setEpisodeIndex(match.episodeIndex)
      setReferenceTime(match.datasetKey === 'gazebo-demo' ? 1 : match.datasetKey === 'ros-pai-cube' ? 3 : 0)
      setDemoEnd(match.datasetKey === 'ros-pai-cube' ? Math.min(6, match.durationS) : match.durationS)
    }
    setSearchResult(null); setActionMessage('')
    setVideoUrl(url); setVideoOrigin('external')
    setVideoName(name)
  }

  const chooseVideo = async (file: File | undefined) => {
    if (!file) return
    setError(''); setUrlBusy(true)
    try {
      const form = new FormData()
      form.append('file', file)
      const identified = await readJson(await fetch('/api/demo/identify-video', { method: 'POST', body: form })) as { demoMatches: DemoMatch[] }
      activateExternalVideo(URL.createObjectURL(file), file.name, identified.demoMatches)
      setVideoSelection(identified.demoMatches.length ? 'dataset' : 'local')
    } catch (e) { setError((e as Error).message) }
    finally { setUrlBusy(false) }
  }

  const openVideoUrl = async (requestedUrl = videoUrlInput) => {
    const url = requestedUrl.trim()
    if (!url) { setError('Please enter a video URL'); return }
    setError(''); setUrlBusy(true)
    try {
      const loaded = await requestJson('/api/video-url', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url }),
      }, 60000) as { videoUrl: string; name: string; demoMatches: DemoMatch[] }
      activateExternalVideo(loaded.videoUrl, loaded.name, loaded.demoMatches)
      setVideoSelection('url')
    } catch (e) { setError((e as Error).message) }
    finally { setUrlBusy(false) }
  }

  // Arms that move, the one whose camera shows the object first.
  function armsFor(info: DemoInfo): Arm[] {
    const moving = info.movingArms ?? []
    return info.arm && moving.includes(info.arm) ? [info.arm, ...moving.filter(arm => arm !== info.arm)] : moving
  }

  // Connect what the dataset or package needs. Connected arms stay connected, also
  // ones that are not needed: without torque they would drop.
  async function connectArms(arms: Arm[], camera?: string) {
    if (!arms.length || robotMode !== 'hardware') return false
    setRobotError(''); setConnectStage(`Connecting the ${armList(arms)} …`)
    try {
      const result = await requestJson('/api/robot/connect-arms', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ arms }) }, 120000) as { connectedArms: Arm[] }
      setConnectedArms(result.connectedArms); setRobotConnected(true)
      if (!camera) return true
      setConnectStage(`Opening camera ${camera} …`)
      try {
        await requestJson('/api/camera/source', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ index: cameraIndex, device: camera }) }, 15000)
        setCameraDevice(camera); setSourceMode('camera'); setLive(null); setLiveError(''); setCameraActive(true)
      } catch (e) { setLiveError((e as Error).message) }
      return true
    } catch (e) { setRobotError((e as Error).message); return false }
    finally { setConnectStage('') }
  }

  const loadDatasetEpisode = async (index: number, showVideo: boolean, key = datasetKey, preserveReference = false) => {
    const requestId = ++episodeRequestId.current
    if (key === 'gazebo-demo') { setPrompt('red cylinder'); setActivePrompt('red cylinder') }
    if (key === 'ros-pai-cube') { setPrompt('orange cube'); setActivePrompt('orange cube') }
    setEpisodeIndex(index); setError('')
    if (showVideo && !preserveReference) {
      setSelectedDemoStart(null); setSelectedDemoEpisodeIndex(null)
      setReference(null); referenceDemoStart.current = null; referenceEpisodeIndex.current = null
    }
    try {
      const query = new URLSearchParams({ episode_index: String(index), dataset_key: key })
      const info = await readJson(await fetch(`/api/demo/info?${query}`)) as DemoInfo
      if (requestId !== episodeRequestId.current) return
      // For a two-arm recording the backend answers with the view of the arm that moves.
      const view = info.datasetKey ?? key
      setDatasetKey(view); setDemoInfo(info); setNeededArms(armsFor(info))
      if (!showVideo) return
      setImages([])
      referenceDemoStart.current = null; referenceEpisodeIndex.current = null; referenceBlob.current = null
      setShowReferencePreview(false)
      setIsDemoVideo(true); setVideoOrigin('dataset')
      setVideoSelection('dataset')
      setReferenceTime(key === 'gazebo-demo' ? 1 : key === 'ros-pai-cube' ? 3 : 0)
      setVideoUrl(`/api/demo/video?${new URLSearchParams({ episode_index: String(index), dataset_key: view })}`)
      setVideoName(`${info.name} · Episode ${index}`)
      setDemoEnd(key === 'ros-pai-cube' ? Math.min(6, info.durationS) : info.durationS)
      await connectArms(armsFor(info), info.arm ?? undefined)
    } catch (e) { if (requestId === episodeRequestId.current) setError((e as Error).message) }
  }

  const syncDemoVideoTime = (video: HTMLVideoElement) => {
    if (!isDemoVideo || !demoInfo) return
    const local = video.currentTime - demoInfo.videoStartS
    const bounded = Math.max(0, Math.min(local, demoInfo.durationS))
    if (Math.abs(local - bounded) > 0.01) {
      video.pause()
      video.currentTime = demoInfo.videoStartS + bounded
    }
    setReferenceTime(bounded)
  }

  const grabVideoFrame = async () => {
    const video = videoRef.current
    if (!video || !video.videoWidth) { setError('Video is not loaded yet'); return null }
    video.pause()
    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth; canvas.height = video.videoHeight
    canvas.getContext('2d')!.drawImage(video, 0, 0)
    const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/png'))
    const demoStart = isDemoVideo && demoInfo ? video.currentTime - demoInfo.videoStartS : null
    return blob && { blob, demoStart, episode: isDemoVideo ? episodeIndex : null }
  }

  const closeBoxEditor = () => {
    if (boxDraft) URL.revokeObjectURL(boxDraft.url)
    setBoxDraft(null)
  }

  // Another source or video: the frame in the box editor is no longer the one shown.
  useEffect(() => closeBoxEditor(), [trainingSource, videoUrl])

  const sourceVideo = !!videoUrl && trainingSource !== 'package' && videoOrigin === trainingSource
  // A reference from another source does not hide this source's video.
  const showVideo = sourceVideo && !(showReferencePreview && reference && referenceOrigin === trainingSource)
  // YOLOE finds the object either by text or by a drawn box, never by both.
  const byBox = !!boxDraft || !!reference?.promptBox
  // Draw on the shown video frame, or on the current reference without its mask.
  const openBoxEditor = async (fromVideo: boolean) => {
    setError('')
    try {
      if (fromVideo) {
        const frame = await grabVideoFrame()
        if (frame) setBoxDraft({ ...frame, url: URL.createObjectURL(frame.blob) })
        return
      }
      const response = await fetch('/api/reference/frame', { cache: 'no-store' })
      if (!response.ok) await readJson(response)
      setBoxDraft({ url: URL.createObjectURL(await response.blob()), blob: null, demoStart: null, episode: null })
    } catch (e) { setError((e as Error).message) }
  }

  // The box shows YOLOE the object; the description stays as its name.
  const applyBox = async (box: Box) => {
    if (!boxDraft) return
    const name = prompt.trim() || activePrompt
    if (boxDraft.blob) {
      if (!await submitReference(boxDraft.blob, true, name, boxDraft.demoStart, boxDraft.episode, box)) return
      setReferenceOrigin(videoOrigin ?? 'external')
    } else {
      setBusyLabel('Segmenting the reference with the drawn box …'); setError('')
      try {
        setReference(await requestJson('/api/reference/prompt', { method: 'POST',
          headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ prompt: name, box }) }, 60000) as Analysis)
        referenceBox.current = box
      } catch (e) { setError(`${(e as Error).message}. The previous mask is kept.`); return }
      finally { setBusyLabel('') }
    }
    setRefSeg(true); setPrompt(name); setActivePrompt(name)
    setLive(null); resetVideoAnalysis(); setSearchResult(null); setShowReferencePreview(true)
    closeBoxEditor()
  }

  const connectRobot = async (settings = { port: robotPort, mode: robotMode, gazebo_url: gazeboUrl }, selectedCameraIndex = cameraIndex, selectedCameraDevice = cameraDevice) => {
    setRobotError(''); setConnectStage(settings.mode === 'gazebo' ? 'Connecting to Gazebo …' : `Connecting to the arm on ${settings.port || 'the default port'} …`)
    try {
      await requestJson('/api/robot/connect', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(settings) }, 90000)
      setRobotConnected(true)
      let cameraReady = settings.mode === 'gazebo'
      if (settings.mode === 'hardware') {
        setConnectStage(`Arm connected · opening camera ${selectedCameraDevice ? `camera_${selectedCameraDevice}` : selectedCameraIndex} …`)
        try {
          await requestJson('/api/camera/source', { method: 'POST',
            headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ index: selectedCameraIndex, device: selectedCameraDevice || null }) }, 15000)
          setLiveError('')
          cameraReady = true
        } catch (e) { setLiveError((e as Error).message) }
      }
      setSourceMode('camera'); setCameraActive(cameraReady); setLive(null)
      return true
    } catch (e) { setRobotError((e as Error).message); return false }
    finally { setConnectStage('') }
  }

  const restoreAndReconnect = async () => {
    const config = readSavedConfig()
    if (!config) { setRobotError('No saved configuration yet'); return }
    setReconnectBusy(true); setRobotError(''); setReconnectStage('Checking robot status …')
    try {
      let status = await requestJson('/api/status', {}, 5000) as { robotConnected: boolean; robotTaskBusy: boolean; defaultFollowerPort: string }
      if (status.robotTaskBusy) {
        setReconnectStage('Stopping the running robot task …')
        await requestJson('/api/robot/stop', { method: 'POST' }, 5000)
        for (let attempt = 0; attempt < 120 && status.robotTaskBusy; attempt++) {
          setReconnectStage(`Waiting for robot task … ${Math.ceil((120 - attempt) / 4)} s`)
          await new Promise(resolve => window.setTimeout(resolve, 250))
          status = await requestJson('/api/status', {}, 5000)
        }
        if (status.robotTaskBusy) throw new Error('The running robot task could not be stopped within 30 seconds')
      }
      // Two-arm recording: connect the arms it needs instead of a port; connected ones stay.
      let arms = neededArms
      if (config.trainingSource !== 'package' && config.videoSelection === 'dataset') {
        const query = new URLSearchParams({ episode_index: String(config.episodeIndex), dataset_key: config.datasetKey })
        arms = armsFor(await requestJson(`/api/demo/info?${query}`, {}, 15000) as DemoInfo)
      }
      const useArms = config.robotMode === 'hardware' && arms.length > 0
      if (status.robotConnected && !useArms) {
        setReconnectStage('Closing the previous connection …')
        await requestJson('/api/robot/disconnect', { method: 'POST' }, 15000)
        setRobotConnected(false)
      }
      const port = config.robotPort || status.defaultFollowerPort
      setRobotMode(config.robotMode); setRobotPort(port); setGazeboUrl(config.gazeboUrl)
      setThreshold(config.threshold); setMinIou(config.minIou)
      setMaxScaleError(config.maxScaleError); setRadiusCm(config.radiusCm); setMaxRollDeg(config.maxRollDeg)
      setPrompt(config.prompt); setActivePrompt(config.prompt); setCameraIndex(config.cameraIndex); setCameraDevice(config.cameraDevice ?? '')
      setVideoUrlInput(config.videoUrlInput); setDemoEnd(config.demoEnd)
      setReconnectStage('Connecting robot and camera …')
      const connected = useArms ? await connectArms(arms, arms[0]) : await connectRobot({ port, mode: config.robotMode, gazebo_url: config.gazeboUrl }, config.cameraIndex, config.cameraDevice ?? '')
      if (!connected) return
      setReconnectStage('Connected · loading video …')
      // Video URLs may trigger a large download. Restore them after the robot
      // connection so network latency cannot hold the reconnect button open.
      void (async () => {
        try {
          if (config.videoSelection === 'url' && config.videoUrlInput) {
            await openVideoUrl(config.videoUrlInput)
          } else if (config.videoSelection === 'dataset') {
            await loadDatasetEpisode(config.episodeIndex, true, config.datasetKey,
              reference?.datasetKey === config.datasetKey && selectedDemoEpisodeIndex === config.episodeIndex)
          } else {
            setError('Local video files have to be chosen again after a browser restart.')
          }
          setReferenceTime(config.referenceTime)
        } finally { setReconnectStage('') }
      })()
    } catch (e) { setRobotError((e as Error).message); setReconnectStage('') }
    finally { setReconnectBusy(false) }
  }

  const disconnectRobot = async () => {
    setRobotError(''); setConnectStage('Disconnecting the arm …')
    try {
      await readJson(await fetch('/api/robot/disconnect', { method: 'POST' }))
      setRobotConnected(false); setConnectedArms([])
      if (robotMode === 'gazebo') { setCameraActive(false); setLive(null) }
    } catch (e) { setRobotError((e as Error).message) }
    finally { setConnectStage('') }
  }

  const searchPose = async () => {
    setTaskError(''); setSearchResult(null); setActionMessage(''); setSearchMeasurementCount(0); setYoloeWarning(null); setSearchBusy(true)
    try {
      const result = await readJson(await fetch('/api/robot/search', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ threshold, min_iou: minIou, max_scale_error: maxScaleError, radius_cm: radiusCm, max_roll_deg: maxRollDeg }),
      })) as SearchResult
      setSearchResult(result)
      setYoloeWarning(result)
    } catch (e) {
      if (stoppedByUser(e)) setActionMessage('Search stopped. The arm holds its pose.')
      else setTaskError((e as Error).message)
    }
    finally { setSearchBusy(false) }
  }

  const loadReferencePose = async () => {
    setTaskError(''); setActionMessage(''); setInitialPoseBusy(true); setSearchResult(null)
    try {
      const result = await readJson(await fetch('/api/robot/reference-pose', { method: 'POST' })) as { cubeReset?: boolean }
      setActionMessage(result.cubeReset ? 'Reference pose loaded and cube put back.' : 'Reference pose loaded.')
    } catch (e) {
      if (stoppedByUser(e)) setActionMessage('Stopped. The arm holds its pose.')
      else setTaskError((e as Error).message)
    }
    finally { setInitialPoseBusy(false) }
  }

  const randomizeCube = async () => {
    setTaskError(''); setCubeBusy(true)
    try {
      const result = await readJson(await fetch('/api/robot/sim/randomize-cube', { method: 'POST' })) as { offsetXCm: number; offsetYCm: number }
      setSearchResult(null)
      setActionMessage(`Cube moved by ${Math.hypot(result.offsetXCm, result.offsetYCm).toFixed(1)} cm. Search the pose again.`)
    } catch (e) { setTaskError((e as Error).message) }
    finally { setCubeBusy(false) }
  }

  const executeAction = async () => {
    setTaskError(''); setActionMessage(''); setExecuteBusy(true)
    try {
      const result = await readJson(await fetch('/api/robot/execute', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ end_s: demoEnd, check_collisions: checkCollisions }),
      })) as { actionsSent: number; fromMatchedPose?: boolean; ignoredCollisions?: { pair: string; firstAction: number }[]; earlierChangeOverS?: number | null }
      const notes = [
        result.fromMatchedPose ? '' : 'It started from the current pose, without a search match.',
        result.earlierChangeOverS != null ? `The arm switched to the demonstration's path at ${result.earlierChangeOverS.toFixed(1)} s, earlier than marked, because the marked path was out of reach.` : '',
        result.ignoredCollisions?.length ? `Collision check was off: ${result.ignoredCollisions.length} self-collision${result.ignoredCollisions.length > 1 ? 's' : ''} ignored (details in the motion log).` : '',
      ].filter(Boolean)
      setActionMessage(['Action done.', ...notes].join(' '))
    } catch (e) {
      if (stoppedByUser(e)) setActionMessage('Action stopped. The arm holds its pose.')
      else setTaskError((e as Error).message)
    } finally { setExecuteBusy(false) }
  }

  const stopRobotTask = async () => {
    try { await readJson(await fetch('/api/robot/stop', { method: 'POST' })) }
    catch (e) { setTaskError((e as Error).message) }
  }

  const changeRefSeg = (enabled: boolean) => {
    setRefSeg(enabled)
    if (referenceBlob.current) void submitReference(referenceBlob.current, enabled, activePrompt, referenceDemoStart.current, referenceEpisodeIndex.current, referenceBox.current)
  }

  // With a video shown, its current frame becomes the reference. Otherwise a new
  // object description only changes the mask: the reference frame, dataset,
  // episode, time, package and search limits stay. If YOLOE finds nothing, the old
  // mask and description stay and the message says so.
  const applyPrompt = async () => {
    const next = prompt.trim()
    if (!next) { setError('Please describe an object.'); return }
    if (showVideo) {
      // The frame the video is stopped at becomes the reference.
      const frame = await grabVideoFrame()
      if (frame && await submitReference(frame.blob, true, next, frame.demoStart, frame.episode)) {
        setRefSeg(true); setReferenceOrigin(videoOrigin ?? 'external')
        setActivePrompt(next); setLive(null); resetVideoAnalysis(); setShowReferencePreview(true)
      }
      return
    }
    if (!reference || !refSeg) {
      setActivePrompt(next); setLive(null); resetVideoAnalysis()
      return
    }
    setBusyLabel(`Segmenting the reference again with "${next}" …`); setError('')
    try {
      const updated = await requestJson('/api/reference/prompt', { method: 'POST',
        headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ prompt: next }) }, 60000) as Analysis
      setReference(updated); referenceBox.current = null
      setActivePrompt(next); setLive(null); resetVideoAnalysis(); setSearchResult(null)
    } catch (e) {
      setError(`${(e as Error).message}. The previous mask ("${activePrompt}") is kept.`)
    } finally { setBusyLabel('') }
  }

  const applyCamera = async () => {
    if (robotConnected && robotMode === 'gazebo') return
    setLiveError(''); setLive(null)
    try {
      const response = await fetch('/api/camera/source', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ index: cameraIndex, device: cameraDevice || null }),
      })
      await readJson(response)
      setCameraActive(true)
    } catch (e) { setLiveError((e as Error).message) }
  }

  const switchSource = (mode: 'camera' | 'video') => {
    if (mode === sourceMode) return
    setSourceMode(mode)
    setLive(null)
    if (mode === 'video') {
      setCameraActive(false)
      void fetch('/api/camera/close', { method: 'POST' })
    } else {
      resetVideoAnalysis()
      if (robotConnected && robotMode === 'gazebo') setCameraActive(true)
    }
  }

  const comparison = live?.comparison
  const sizeSimilarity = comparison ? 100 * Math.min(comparison.scaleRatio, 1 / comparison.scaleRatio) : null

  // Everything the page is waiting for or that blocks it, shown at the top.
  const liveAgeS = liveUpdatedAt === null ? null : (now - liveUpdatedAt) / 1000
  const liveWaiting = cameraActive && sourceMode === 'camera' && !robotBusy && !liveError
  const activities: { kind: 'wait' | 'error' | 'info'; text: string }[] = []
  const add = (kind: 'wait' | 'error' | 'info', text: string | false | null | undefined) => { if (text) activities.push({ kind, text }) }
  add('error', !backendReachable && 'Backend not reachable: is uvicorn running on port 8000? Retrying every 2 s …')
  add('wait', connectStage)
  add('wait', reconnectStage)
  add('wait', busyLabel)
  add('wait', urlBusy && 'Loading the video and matching it to the dataset …')
  add('wait', searchBusy && `Pose search running · measurement ${searchMeasurementCount || '…'}`)
  add('wait', executeBusy && 'Action running on the robot …')
  add('wait', initialPoseBusy && 'Arm moving to the reference pose …')
  add('wait', cubeBusy && 'Moving the cube in Gazebo …')
  add('wait', exportBusy && `Exporting action package "${exportName.trim()}" …`)
  add('wait', videoBusy && 'Segmenting the video frame with YOLOE …')
  add('info', backendTaskBusy && !robotBusy && 'A robot task is running in the backend (started outside this page, e.g. by RoboCrew)')
  add('wait', liveWaiting && liveUpdatedAt === null && 'Waiting for the first camera measurement (the first YOLOE run loads the model) …')
  add('error', liveWaiting && liveAgeS !== null && liveAgeS > 15 && `No new camera measurement for ${Math.round(liveAgeS)} s`)

  return <div className="app">
    <header className="topbar">
      <div className="brand"><span className="brand-mark">◉</span><span>OneShotRoutine</span></div>
      <div className="status"><i className={(sourceMode === 'video' ? !!liveVideoUrl : cameraActive) && !liveError ? 'on' : ''} />{sourceMode === 'video' ? liveVideoUrl ? 'Video loaded' : 'No video' : cameraActive && !liveError ? robotMode === 'gazebo' ? 'Gazebo active' : 'Camera active' : 'Camera not connected'}</div>
    </header>

    <main>
      <div className="intro"><div><p className="eyebrow">VISUAL SERVOING · EXPERIMENT</p><h1>Reference and live view</h1><p>Choose a training frame and compare it with the SO-101 camera or a test video.</p></div></div>

      {activities.length > 0 && <div className="activity-bar" role="status" aria-live="polite">
        {activities.map(item => <span key={item.text} className={`activity ${item.kind}`}>{item.kind === 'wait' && <i className="spinner" aria-hidden="true" />}{item.text}</span>)}
      </div>}

      <section className="prompt-bar" aria-label="Robot parameters">
        <div className="settings-row">
          <label htmlFor="robot-mode">Robot</label>
          <Gate reason={(robotConnected ? 'Disconnect the robot to change the mode' : '') || robotBusyReason}><select id="robot-mode" value={robotMode} onChange={e => setRobotMode(e.target.value as 'hardware' | 'gazebo')}><option value="hardware">SO-101 Follower</option><option value="gazebo">Gazebo / ROS 2</option></select></Gate>
          {robotMode === 'gazebo' ? <><label htmlFor="gazebo-url">Bridge URL</label><Gate reason={(robotConnected ? 'Disconnect the robot to change this' : '') || robotBusyReason}><input id="gazebo-url" className="port-input" value={gazeboUrl} onChange={e => setGazeboUrl(e.target.value)} /></Gate></> : neededArms.length ? <small>Needs: {armList(neededArms)} · camera {reference?.arm ?? neededArms[0]}</small> : <><label htmlFor="robot-port">Follower port</label><Gate reason={(robotConnected ? 'Disconnect the robot to change the port' : '') || robotBusyReason}><input id="robot-port" className="port-input" value={robotPort} onChange={e => setRobotPort(e.target.value)} placeholder="/dev/tty.usbmodem…" list="follower-ports" /></Gate><datalist id="follower-ports">{Object.entries(armPorts).map(([arm, port]) => <option key={arm} value={port}>{arm} arm</option>)}</datalist></>}
          <Gate reason={(!backendReachable ? 'Backend not reachable' : '') || ((robotMode === 'hardware' && neededArms.length ? !missingArms.length : robotConnected) ? 'Already connected' : '') || robotBusyReason} show><button onClick={() => void (robotMode === 'hardware' && neededArms.length ? connectArms(neededArms, reference?.arm ?? neededArms[0]) : connectRobot())}>{robotMode === 'hardware' && missingArms.length ? `Connect ${armList(missingArms)}` : 'Connect'}</button></Gate>
          <Gate reason={(!robotConnected ? 'Not connected' : '') || robotBusyReason}><button className="ghost" onClick={() => void disconnectRobot()}>Disconnect</button></Gate>
          <Gate reason={(!backendReachable ? 'Backend not reachable' : '') || robotBusyReason}><button className="ghost" onClick={() => void restoreAndReconnect()}>{reconnectBusy ? 'Reconnecting …' : 'Load last configuration & connect'}</button></Gate>
          <small>{robotConnected ? robotMode === 'gazebo' ? 'Gazebo connected' : connectedArms.length ? `Connected: ${armList(connectedArms)}` : 'Follower connected' : 'Not connected'}</small>
        </div>
        {robotError && <p className="error">{robotError}</p>}
      </section>

      <div className="workspace">
        <section className="panel">
          <div className="panel-heading"><div><span className="step">01</span><h2>Training frame</h2></div><label className="switch-label"><input type="checkbox" checked={refSeg} onChange={e => changeRefSeg(e.target.checked)} /><span className="switch" />Segmentation</label></div>
          <div className="card-step">
          <p className="source-question">Where does the reference come from? Choose one:</p>
          <div className="source-choice" role="tablist" aria-label="Reference source">
            <button role="tab" aria-selected={trainingSource === 'package'} className={trainingSource === 'package' ? 'active' : ''} onClick={() => setTrainingSource('package')}><b>1</b> Action package<small>exported reference, actions and limits</small></button>
            <button role="tab" aria-selected={trainingSource === 'dataset'} className={trainingSource === 'dataset' ? 'active' : ''} onClick={() => setTrainingSource('dataset')}><b>2</b> Raw dataset<small>LeRobot recording · pick a frame, export a package</small></button>
            <button role="tab" aria-selected={trainingSource === 'external'} className={`minor${trainingSource === 'external' ? ' active' : ''}`} onClick={() => setTrainingSource('external')}>External source<small>image / video · pose search only</small></button>
          </div>
          <div className="source-body">
            {trainingSource === 'package' && <>
              <div className="video-url-row"><Gate reason={robotBusyReason || (busyLabel && `Wait: ${busyLabel}`) || (!packages.length ? `No packages in ${packagesDir || 'exports/'}` : '')}><select id="action-package" aria-label="Action package" className="package-select" value={packageChoice} onChange={e => setPackageChoice(e.target.value)} onFocus={refreshPackages}>{packages.length ? packages.map(item => <option key={item.name} value={item.name}>{item.name} · "{item.prompt}"{item.requires?.arms.length ? ` · ${armList(item.requires.arms)}` : ''} · {item.referenceS.toFixed(1)}–{item.endS.toFixed(1)} s · {item.actionCount} actions</option>) : <option value="">No packages in {packagesDir || 'exports/'}</option>}</select></Gate><Gate reason={(!packageChoice ? 'Choose a package first' : '') || robotBusyReason || (busyLabel && `Wait: ${busyLabel}`)}><button onClick={() => void loadPackage()}>Load package</button></Gate></div>
              {reference?.packageName && <p className="reference-confidence">Put down {reference.placeMode === 'relative' ? 'relative to the object' : reference.placeMode === 'absolute' ? `where the demo did${reference.followObjectUntilS != null && reference.fixedPlaceFromS != null ? ` · follows the object until ${reference.followObjectUntilS.toFixed(1)} s, at the fixed place from ${reference.fixedPlaceFromS.toFixed(1)} s` : ''}` : 'as the app default'}{reference.searchLimits && Object.keys(reference.searchLimits).length ? ` · search limits from the package: ${[reference.searchLimits.threshold != null && `LPIPS ≤ ${reference.searchLimits.threshold}`, reference.searchLimits.minIou != null && `IoU ≥ ${reference.searchLimits.minIou}`, reference.searchLimits.maxScaleError != null && `size error ≤ ${reference.searchLimits.maxScaleError}`, reference.searchLimits.radiusCm != null && `radius ${reference.searchLimits.radiusCm} cm`, reference.searchLimits.maxRollDeg != null && `roll ±${reference.searchLimits.maxRollDeg}°`].filter(Boolean).join(', ')}` : ''}</p>}
            </>}
            {trainingSource === 'dataset' && <>
              <div className="toolbar">
                <label className="episode-select">Dataset <Gate reason={robotBusyReason}><select aria-label="Dataset" value={baseKey(datasetKey)} onChange={e => void loadDatasetEpisode(0, true, e.target.value)}>{(datasets.some(item => item.key === baseKey(datasetKey)) ? datasets : [...datasets, { key: baseKey(datasetKey), label: baseKey(datasetKey) }]).map(item => <option key={item.key} value={item.key}>{item.label}</option>)}</select></Gate></label>
                {demoInfo && <><label className="episode-select">Episode <Gate reason={robotBusyReason}><select aria-label="Episode index" value={episodeIndex} onChange={e => void loadDatasetEpisode(Number(e.target.value), true, baseKey(datasetKey))}>{Array.from({ length: demoInfo.totalEpisodes }, (_, index) => <option key={index} value={index}>{index}</option>)}</select></Gate></label></>}<Gate reason={robotBusyReason}><button onClick={() => void loadDatasetEpisode(episodeIndex, true)}>Load demo video</button></Gate>
              </div>
              {demoInfo?.arm && <div className="toolbar arm-info"><small>{!demoInfo.movingArms?.length ? 'No arm moves in this episode: nothing to connect' : `Moves: ${armList(demoInfo.movingArms)} · camera ${demoInfo.arm}`}</small>
                {(demoInfo.movingArms?.length ?? 0) > 1 && <label className="episode-select">Search with <Gate reason={robotBusyReason}><select aria-label="Arm that searches the object" value={demoInfo.arm} onChange={e => void loadDatasetEpisode(episodeIndex, true, `${baseKey(datasetKey)}:${e.target.value}`)}>{demoInfo.movingArms!.map(arm => <option key={arm} value={arm}>{arm} arm and camera</option>)}</select></Gate></label>}</div>}
              <small className="video-link-status">Play the episode, stop at the frame the robot should look for, then apply a text or draw a box. The actions start at this frame.</small>
            </>}
            {trainingSource === 'external' && <>
              <small className="video-link-status minor-note">Less common: an image or video from elsewhere. The pose search works with it; actions only if the video is a known dataset episode.</small>
              <div className="toolbar">
                <label className="file-button secondary">Choose images<input type="file" accept="image/*" multiple onChange={e => chooseImages(e.target.files)} /></label>
                <label className="file-button secondary">Choose video<input type="file" accept="video/*" onChange={e => void chooseVideo(e.target.files?.[0])} /></label>
                {urlBusy && <small>Loading video and matching it to the dataset …</small>}
              </div>
              <div className="video-url-row"><Gate reason={urlBusy ? 'A video is loading' : ''}><input id="training-video-url" aria-label="Video URL" type="url" value={videoUrlInput} onChange={e => setVideoUrlInput(e.target.value)} onKeyDown={e => { if (e.key === 'Enter') void openVideoUrl() }} placeholder="Video URL: https://…/video.mp4" /></Gate><Gate reason={urlBusy ? 'A video is loading' : ''}><button className="ghost" onClick={() => void openVideoUrl()}>{urlBusy ? 'Loading video …' : 'Open URL'}</button></Gate></div>
              {images.length > 0 && <div className="source-row"><span>{images.length} training images</span><select value={selectedImage} onChange={e => { const i = Number(e.target.value); setSelectedImage(i); void submitReference(images[i], refSeg) }}>{images.map((file, i) => <option key={`${file.name}-${i}`} value={i}>{i + 1}. {file.name}</option>)}</select></div>}
              {videoUrl && videoOrigin === 'external' && <small className="video-link-status">{isDemoVideo ? `LeRobot episode ${episodeIndex} recognized · joint actions available` : 'No matching local LeRobot video file found · reference pose and actions need the corresponding episode'}</small>}
            </>}
          </div>
          </div>
          <div className="card-step">
          <p className="source-question">How should YOLOE find the object? Choose one:</p>
          <div className="object-choice" role="group" aria-label="How YOLOE finds the object: by text or by box">
            <div className={`object-option${byBox ? '' : ' active'}`}>
              <div className="object-option-head"><label htmlFor="object-prompt">Text description</label>{!byBox && <span className="in-use">in use</span>}</div>
              <div className="object-option-row">
                <Gate reason={robotBusyReason}><input id="object-prompt" value={prompt} onChange={e => setPrompt(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && !busy && !boxDraft) void applyPrompt() }} placeholder="e.g. spray bottle" /></Gate>
                <Gate reason={robotBusyReason || (boxDraft && 'Finish or cancel the box first') || (busyLabel && `Wait: ${busyLabel}`)}><button className={byBox ? 'ghost' : ''} onClick={() => void applyPrompt()}>Apply object</button></Gate>
              </div>
              <small>{byBox ? 'Only the name now. "Apply object" switches back to text.' : showVideo ? 'English term · picks the object in the current video frame' : 'English term · picks the object in the image below'}</small>
            </div>
            <span className="object-choice-or">or</span>
            <div className={`object-option${byBox ? ' active' : ''}`}>
              <div className="object-option-head"><strong>Bounding box</strong>{byBox && <span className="in-use">{boxDraft ? 'drawing' : 'in use'}</span>}</div>
              <div className="object-option-row">
                <Gate reason={robotBusyReason || (boxDraft && 'Draw the box in the image below') || (busyLabel && `Wait: ${busyLabel}`) || (!showVideo && !reference ? 'Load a video or an image first' : '') || (GAZEBO_DATASETS.includes((showVideo ? isDemoVideo && datasetKey : reference?.datasetKey) || '') ? 'Gazebo demos use the red mask' : '')} show><button className={byBox ? '' : 'ghost'} onClick={() => void openBoxEditor(showVideo)}>{reference?.promptBox ? 'Draw new box' : 'Draw bounding box'}</button></Gate>
              </div>
              <small>{showVideo ? 'Drawn on the current video frame' : 'Drawn on the image below'}</small>
            </div>
          </div>
          </div>
          <div className="card-step">
          <p className="source-question">{showVideo ? 'Video frame' : 'Reference frame'}</p>
          {(() => {
            return <>
              {sourceVideo && !showVideo && !boxDraft && <div className="toolbar"><Gate reason={busyLabel && `Wait: ${busyLabel}`}><button className="ghost" onClick={() => setShowReferencePreview(false)}>← Back to video</button></Gate><small>Choose another frame</small></div>}
              {showVideo && isDemoVideo && !boxDraft && <div className="demo-time"><label>Time (s) <input type="number" min="0" max={demoInfo?.durationS} step={1 / (demoInfo?.fps || 30)} value={Number(referenceTime.toFixed(2))} onChange={e => { const t = Number(e.target.value); setReferenceTime(t); if (videoRef.current && demoInfo && Number.isFinite(t)) videoRef.current.currentTime = demoInfo.videoStartS + t }} /></label><span>{videoName}</span></div>}
              {boxDraft && <BoxEditor url={boxDraft.url} initial={boxDraft.blob ? null : reference?.promptBox ?? null} busy={busy} onUse={box => void applyBox(box)} onCancel={closeBoxEditor} />}
              <div className="frame training-screen" style={{ display: boxDraft ? 'none' : undefined }}>
                {videoUrl && <video ref={videoRef} src={videoUrl} controls playsInline preload="metadata" style={{ display: showVideo ? 'block' : 'none' }} onLoadedMetadata={e => { if (isDemoVideo && demoInfo) e.currentTarget.currentTime = demoInfo.videoStartS + referenceTime }} onTimeUpdate={e => syncDemoVideoTime(e.currentTarget)} onSeeked={e => syncDemoVideoTime(e.currentTarget)} onError={() => setError('The browser cannot play this video format')} />}
                {!showVideo && (reference ? <><img src={reference.image} alt="Selected training frame" /><ObjectOverlay data={reference} /></> : <div className="placeholder"><div className="placeholder-icon">▧</div><strong>No reference frame</strong><span>{trainingSource === 'package' ? 'Choose an action package and load it.' : trainingSource === 'dataset' ? 'Load a demo video.' : 'Choose images or a video.'}</span></div>)}
                {busy && <div className="loading">Analyzing reference image …</div>}
              </div>
            </>
          })()}
          </div>
          {reference && <p className="reference-origin">Reference: {referenceOrigin === 'package' ? `action package "${reference.packageName}"` : referenceOrigin === 'dataset' && selectedDemoStart !== null ? `${reference.datasetKey} · episode ${selectedDemoEpisodeIndex ?? 0} · frame at ${selectedDemoStart.toFixed(2)} s` : selectedDemoStart !== null ? `external video (dataset episode, frame at ${selectedDemoStart.toFixed(2)} s)` : 'external image'}{referenceOrigin && referenceOrigin !== trainingSource ? ' · choosing a reference here replaces it' : ''}</p>}
          {reference?.object && <ReferenceConfidence data={reference} />}
          {reference && !reference.object && refSeg && <p className="reference-confidence low">YOLOE finds nothing in the reference frame: adjust the object description and press "Apply object", or draw a box around the object.</p>}
          {reference?.normalized && <div className="normalized"><img src={reference.normalized} alt="Normalized reference object" /><span>Object on white background<br /><small>normalized for the perspective comparison</small></span></div>}
          {exportableReference && <div className="export-cta"><Gate reason={robotBusyReason || (!reference?.object ? 'The reference frame has no object mask' : '')}><button onClick={() => void openExportReview()}>Export as action package …</button></Gate><small>{exportMessage || 'Review video, reference frame, search limits and end of the action before saving.'}</small></div>}
          {error && <p className="error">{error}</p>}
        </section>

        <section className="panel">
          <div className="panel-heading"><div><span className="step">02</span><h2>{robotMode === 'gazebo' ? 'Gazebo view' : 'SO-101 view'}</h2></div><label className="switch-label"><input type="checkbox" checked={liveSeg} onChange={e => { setLiveSeg(e.target.checked); if (sourceMode === 'video') resetVideoAnalysis() }} /><span className="switch" />Segmentation</label></div>
          <div className="toolbar source-tabs"><button className={sourceMode === 'camera' ? '' : 'ghost'} onClick={() => switchSource('camera')}>Camera</button><button className={sourceMode === 'video' ? '' : 'ghost'} onClick={() => switchSource('video')}>Video</button></div>
          {sourceMode === 'camera' ? robotMode === 'gazebo' ? <div className="toolbar camera-controls"><small>Simulated wrist camera via the local ROS 2 bridge</small><button className="ghost" onClick={() => { setCameraActive(false); setLive(null) }}>Pause</button><Gate reason={(!robotConnected ? 'Connect the robot first: the simulated camera comes from Gazebo' : '') || (cameraActive ? 'The camera is already running' : '')}><button onClick={() => setCameraActive(true)}>Resume</button></Gate></div> : <div className="toolbar camera-controls"><label>Camera <select aria-label="Camera device" value={cameraDevice} onFocus={refreshCameraLinks} onChange={e => setCameraDevice(e.target.value)}>{cameraLinks.map(link => <option key={link.name} value={link.name}>{link.name} ({link.target.replace('/dev/', '')})</option>)}{cameraDevice && !cameraLinks.some(link => link.name === cameraDevice) && <option value={cameraDevice}>{cameraDevice} (not connected)</option>}<option value="">by index</option></select></label>{!cameraDevice && <label>Index <input type="number" min="0" max="40" value={cameraIndex} onChange={e => setCameraIndex(Number(e.target.value))} /></label>}<button onClick={applyCamera}>{cameraActive ? 'Reconnect' : 'Connect camera'}</button><button className="ghost" onClick={() => { setCameraActive(false); setLive(null); void fetch('/api/camera/close', { method: 'POST' }) }}>Pause</button></div> : <>
            <div className="toolbar"><label className="file-button">Choose test video<input type="file" accept="video/*" onChange={e => chooseLiveVideo(e.target.files?.[0])} /></label>{liveVideoName && <small className="selected-file">{liveVideoName}</small>}</div>
            {liveVideoUrl && <div className="toolbar video-steps"><Gate reason={videoBusy ? 'A frame is being segmented' : ''}><button onClick={() => void segmentCurrentVideoFrame()}>Segment frame with YOLOE</button></Gate><Gate reason={(videoBusy ? 'A frame is being segmented' : '') || (videoAuto ? 'Stepping automatically: press Stop first' : '')}><button className="ghost" onClick={() => void stepVideo()}>+1 s</button></Gate><Gate reason={videoBusy && !videoAuto ? 'A frame is being segmented' : ''}><button className="ghost" onClick={toggleVideoAuto}>{videoAuto ? 'Stop' : 'Step through automatically'}</button></Gate><small>{videoPosition.toFixed(1)} s</small></div>}
          </>}
          <div className="toolbar">{sourceMode === 'camera' && <label className="switch-label"><input type="checkbox" checked={smoothPreview} onChange={e => setSmoothPreview(e.target.checked)} /><span className="switch" />Smooth video · mask overlaid</label>}</div>
          <div className="live-stage">
            <div className="live-media">
              <div className="frame">{sourceMode === 'video' ? liveVideoUrl ? <div className="video-frame"><video ref={liveVideoRef} src={liveVideoUrl} controls playsInline preload="metadata" onSeeking={() => { if (!programmaticSeekRef.current) resetVideoAnalysis() }} onPlay={() => resetVideoAnalysis()} /><img className="mask-overlay" src={live?.maskOverlay ?? ''} alt="" style={{ display: live?.maskOverlay ? 'block' : 'none' }} /></div> : <div className="placeholder"><div className="placeholder-icon">▧</div><strong>No test video</strong><span>Choose a video and jump to the start time.</span></div> : cameraActive ? smoothPreview ? <div className="video-frame"><img className="live-stream" src={`/api/live-stream?revision=${streamRevision}`} alt="Live video of the SO-101" /><img className="mask-overlay" src={live?.maskOverlay ?? ''} alt="" style={{ display: live?.maskOverlay ? 'block' : 'none' }} /></div> : live ? <img src={live.image} alt="Processed camera frame of the SO-101" /> : <div className="placeholder"><div className="placeholder-icon">◉</div><strong>Waiting for camera image …</strong></div> : <div className="placeholder"><div className="placeholder-icon">◉</div><strong>No camera image</strong><span>Choose a camera index and connect.</span></div>}<MaskSource data={live} /><ObjectOverlay data={live} />{videoBusy && <div className="loading">YOLOE is processing the frame …</div>}</div>
              <div className="search-card">
                <div className="search-card-head"><span>Search criteria</span><small>{(searchBusy || live?.searchActive) ? `search · measurement ${(searchBusy ? searchMeasurementCount : live?.searchSequence) || '…'}` : 'live · green = within the limit'}</small></div>
                <table>
                  <thead><tr><th></th><th>measured</th><th>limit</th></tr></thead>
                  <tbody>
                    <tr className={comparison?.iou == null ? '' : comparison.iou >= minIou ? 'ok' : 'off'}><td>Mask IoU<small>image position{comparison?.objectClipped ? ` · edge contact ${((comparison.borderContactFraction ?? 0) * 100).toFixed(0)} %` : ''}</small></td><td>{comparison?.iou == null ? '—' : comparison.iou.toFixed(3)}</td><td>≥ <Gate reason={robotBusyReason && `Limits are fixed while a robot task runs (${robotBusyReason})`}><input aria-label="Mask IoU limit" type="number" min="0" max="1" step="0.05" value={minIou} onChange={e => setMinIou(Number(e.target.value))} /></Gate></td></tr>
                    <tr className={comparison?.shapeIou == null ? '' : comparison.shapeIou >= minIou ? 'ok' : 'off'}><td>Shape IoU<small>outline without position, size and turn{comparison?.imageRotationDeg ? ` · image turned ${comparison.imageRotationDeg > 0 ? '+' : ''}${comparison.imageRotationDeg.toFixed(0)}°` : ''}</small></td><td>{comparison?.shapeIou == null ? '—' : comparison.shapeIou.toFixed(3)}</td><td>≥ {minIou}</td></tr>
                    <tr className={comparison?.lpips == null ? '' : comparison.lpips <= threshold ? 'ok' : 'off'}><td>LPIPS<small>perspective · smaller = more similar</small></td><td>{comparison?.lpips == null ? '—' : comparison.lpips.toFixed(4)}</td><td>≤ <Gate reason={robotBusyReason && `Limits are fixed while a robot task runs (${robotBusyReason})`}><input aria-label="LPIPS limit" type="number" min="0.001" max="10" step="0.01" value={threshold} onChange={e => setThreshold(Number(e.target.value))} /></Gate></td></tr>
                    <tr className={comparison == null ? '' : Math.abs(Math.log(comparison.scaleRatio)) <= maxScaleError ? 'ok' : 'off'}><td>Size error<small>{comparison ? `${comparison.scaleRatio.toFixed(3)}× · camera: ${comparison.depthDirection}` : 'live size / reference size'}</small></td><td>{comparison == null ? '—' : Math.abs(Math.log(comparison.scaleRatio)).toFixed(3)}</td><td>≤ <Gate reason={robotBusyReason && `Limits are fixed while a robot task runs (${robotBusyReason})`}><input aria-label="Size error limit" type="number" min="0" max="1" step="0.02" value={maxScaleError} onChange={e => setMaxScaleError(Number(e.target.value))} /></Gate></td></tr>
                    <tr className={comparison == null ? '' : comparison.centerDistance <= CENTER_TOLERANCE ? 'ok' : 'off'}><td>Centroid distance<small>{comparison ? `Δx ${(100 * comparison.centerDx).toFixed(1)} %, Δy ${(100 * comparison.centerDy).toFixed(1)} %` : 'of the image size'}</small></td><td>{comparison == null ? '—' : `${(100 * comparison.centerDistance).toFixed(1)} %`}</td><td>≤ {(100 * CENTER_TOLERANCE).toFixed(1)} %<small>fixed</small></td></tr>
                  </tbody>
                </table>
                <div className="search-card-range"><span>Search range</span><label>XYZ radius <Gate reason={robotBusyReason && `Limits are fixed while a robot task runs (${robotBusyReason})`}><input aria-label="XYZ radius in cm" type="number" min="0.5" max="30" step="0.5" value={radiusCm} onChange={e => setRadiusCm(Number(e.target.value))} /></Gate> cm</label><label>Roll ± <Gate reason={robotBusyReason && `Limits are fixed while a robot task runs (${robotBusyReason})`}><input aria-label="Roll range in degrees" type="number" min="0" max="90" step="1" value={maxRollDeg} onChange={e => setMaxRollDeg(Number(e.target.value))} /></Gate> °</label></div>
              </div>
              {comparison?.resolutionMismatch && <p className="error">Camera image {comparison.liveSize} and training frame {comparison.referenceSize} have different aspect ratios. Size and image position are then distorted; the pose search is blocked.</p>}
            </div>
            <aside className="action-rail" aria-label="Robot actions">
              {railBlock && <p className="rail-note">{railBlock}</p>}
              <Gate reason={railBlock || (initialPoseBusy ? '' : robotBusyReason)}><button className="ghost" onClick={() => void loadReferencePose()}>{initialPoseBusy ? 'Loading reference pose …' : robotMode === 'gazebo' && datasetKey === 'ros-pai-cube' ? 'Reset arm and cube' : 'Load reference pose'}</button></Gate>
              {robotMode === 'gazebo' && datasetKey === 'ros-pai-cube' && <Gate reason={railBlock || (reference?.datasetKey !== 'ros-pai-cube' ? 'Only for the ROS PAI cube demo reference' : '') || (cubeBusy ? '' : robotBusyReason)} show={!railBlock && !robotBusy}><button className="ghost" onClick={() => void randomizeCube()}>{cubeBusy ? 'Moving cube …' : 'Move cube randomly'}</button></Gate>}
              <Gate reason={railBlock || searchBlock || (searchBusy ? '' : robotBusyReason)} show={!railBlock && !robotBusy}><button onClick={() => void searchPose()}>{searchBusy ? 'Searching …' : 'Search pose'}</button></Gate>
              <Gate reason={railBlock || executeBlock || (executeBusy ? '' : robotBusyReason)} show={!railBlock && !robotBusy}><button onClick={() => void executeAction()}>{executeBusy ? 'Action running …' : 'Execute action'}</button></Gate>
              {robotBusy && <button className="ghost" onClick={() => void stopRobotTask()}>Stop</button>}
              {(yoloeLost || searchResult || actionMessage || taskError) && <div className="rail-result">
                {yoloeLost && <p className="action-state prompt-warning">⚠ YOLOE lost the object in {yoloeLost} frames in a row. Describe it more precisely than "{activePrompt}" and choose the reference frame again.</p>}
                {searchResult && (searchResult.matched
                  ? <p className="action-state result-ok">✓ Pose found. Ready to execute the action.</p>
                  : <p className="action-state result-off">No matching view found.{searchMisses.length ? ` Still off: ${searchMisses.join(', ')}.` : ''}{searchStop ? <small>{searchStop}</small> : null}</p>)}
                {actionMessage && <p className="action-state">{actionMessage}</p>}
                {taskError && <p className="error">{taskError}</p>}
              </div>}
              <div className="rail-settings">
                <label className="rail-field">Action until (s)<Gate reason={robotBusyReason}><input type="number" min={selectedDemoStart ?? 0} max={reference?.packageEndS ?? demoInfo?.durationS} step="0.1" value={Number(demoEnd.toFixed(2))} onChange={e => setDemoEnd(Number(e.target.value))} /></Gate>{selectedDemoStart !== null && <small>starts at {selectedDemoStart.toFixed(1)} s</small>}</label>
                <label className="switch-label collision-switch" title={robotBusyReason || 'Off: overlaps of the URDF collision bodies are only logged, not blocked'}><input type="checkbox" disabled={!!robotBusyReason} checked={checkCollisions} onChange={e => setCheckCollisions(e.target.checked)} /><span className="switch" />Collision check</label>
                {!checkCollisions && <p className="action-state collision-warning">Self-collisions will not stop the action. Watch the arm and press Stop if needed.</p>}
              </div>
              {robotConnected && <a href="/api/robot/diagnostics" download className="diagnostics-link">Download motion log</a>}
            </aside>
          </div>
          {(live?.source || segmentationLabel) && <p className="footnote">{live?.source ? `Mask: ${live.source}` : ''}{live?.segmentedFrames ? ` · ${live.segmentedFrames} frames segmented (median, as in the search)` : ''}{live?.source && segmentationLabel ? ' · ' : ''}{segmentationLabel ? `Segmentation: ${segmentationLabel}` : ''}</p>}
          {sourceMode === 'camera' && live?.normalized && <div className="normalized"><img src={live.normalized} alt="Normalized live object" /><span>Object on white background<br /><small>normalized for the perspective comparison</small></span></div>}
          {liveError && <p className="error">{liveError}</p>}
        </section>
      </div>


      {exportOpen && reference && exportInfo && selectedDemoStart !== null && <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Export action package" onClick={e => { if (e.target === e.currentTarget && !exportBusy) setExportOpen(false) }}>
        <div className="modal">
          <div className="modal-head"><h2>Export action package</h2><Gate reason={exportBusy ? 'The export is running' : ''}><button className="ghost" onClick={() => setExportOpen(false)}>Close</button></Gate></div>
          <p className="modal-sub">{exportInfo.name} · episode {exportInfo.episodeIndex} · {reference.promptBox ? 'object box' : 'prompt'} "{reference.prompt}"{reference.object?.confidence != null ? ` · YOLOE confidence ${reference.object.confidence.toFixed(2)}` : ''}</p>
          {reference.arm && <p className="modal-sub">Needs: {armList([reference.arm, ...exportArms.filter(arm => arm !== reference.arm)])} · camera {reference.arm} · saved in the package, which connects them when loaded</p>}
          <div className="modal-grid">
            <div>
              <div className="frame modal-video"><video ref={exportVideoRef} src={`/api/demo/video?dataset_key=${encodeURIComponent(reference.datasetKey!)}&episode_index=${exportInfo.episodeIndex}`} controls playsInline preload="metadata"
                onLoadedMetadata={e => { e.currentTarget.currentTime = exportInfo.videoStartS + selectedDemoStart }}
                onTimeUpdate={e => { const t = e.currentTarget.currentTime - exportInfo.videoStartS; setExportTime(t); if (exportPlayUntil.current !== null && t >= exportPlayUntil.current) { e.currentTarget.pause(); exportPlayUntil.current = null } }} /></div>
              <div className="timeline" onClick={e => { const box = e.currentTarget.getBoundingClientRect(); exportSeek(exportInfo.durationS * (e.clientX - box.left) / box.width) }}>
                <div className="timeline-action" style={{ left: `${100 * selectedDemoStart / exportInfo.durationS}%`, width: `${100 * Math.max(0, exportEnd - selectedDemoStart) / exportInfo.durationS}%` }} />
                <div className="timeline-mark reference" style={{ left: `${100 * selectedDemoStart / exportInfo.durationS}%` }} title="Reference frame" />
                {heldMark !== null && fixedMark !== null && fixedMark > heldMark && <div className="timeline-blend" style={{ left: `${100 * heldMark / exportInfo.durationS}%`, width: `${100 * (fixedMark - heldMark) / exportInfo.durationS}%` }} title="Changes over from the found object to the demo's path" />}
                {heldMark !== null && <div className="timeline-mark held" style={{ left: `${100 * heldMark / exportInfo.durationS}%` }} title="1: object held" />}
                {fixedMark !== null && <div className="timeline-mark fixed" style={{ left: `${100 * fixedMark / exportInfo.durationS}%` }} title="2: at the fixed place" />}
                <div className="timeline-mark end" style={{ left: `${100 * exportEnd / exportInfo.durationS}%` }} title="End of the action" />
                <div className="timeline-cursor" style={{ left: `${100 * Math.min(Math.max(exportTime, 0), exportInfo.durationS) / exportInfo.durationS}%` }} />
              </div>
              <div className="timeline-legend"><span className="reference">■ reference {selectedDemoStart.toFixed(2)} s</span>{heldMark !== null && <span className="held">■ 1 held {heldMark.toFixed(2)} s</span>}{fixedMark !== null && <span className="fixed">■ 2 fixed place {fixedMark.toFixed(2)} s</span>}<span className="end">■ end {exportEnd.toFixed(2)} s</span><span>now {exportTime.toFixed(2)} s / {exportInfo.durationS.toFixed(2)} s</span></div>
              <div className="toolbar">
                <button onClick={() => exportSeek(selectedDemoStart, true, exportEnd)}>▶ Play the action</button>
                <button className="ghost" onClick={() => exportSeek(selectedDemoStart)}>Go to reference</button>
                <button className="ghost" onClick={() => exportSeek(exportEnd)}>Go to end</button>
                <Gate reason={exportTime <= selectedDemoStart ? 'Play or seek past the reference frame first' : ''}><button className="ghost" onClick={() => setExportEnd(Math.min(Math.max(exportTime, selectedDemoStart + 0.1), exportInfo.durationS))}>End action here</button></Gate>
              </div>
              <div className="marks">
                <h3>What the arm follows</h3>
                <MarkField number={1} kind="held" title="Object held from" value={heldMark} placeholder="not detected" now={exportTime} onChange={setExportHeld}
                  hint={exportHeld === undefined ? exportDetected?.held != null ? 'detected: the gripper has closed and rests' : 'no grasp detected' : 'set by you'}
                  onAutomatic={exportHeld === undefined ? undefined : () => setExportHeld(undefined)} />
                <MarkField number={2} kind="fixed" title="At the fixed place from" value={fixedMark} placeholder="none" now={exportTime} onChange={setExportFixed}
                  hint={exportFixed === undefined ? exportDetected?.fixed != null ? 'detected: halfway to the release; check it' : 'never put down in the demo' : fixedMark === null ? 'no fixed place' : 'set by you'}
                  onRemove={fixedMark === null ? undefined : () => setExportFixed(null)} onAutomatic={exportFixed === undefined ? undefined : () => setExportFixed(undefined)} />
                <p>{fixedMark === null ? 'Follows the found object to the end, e.g. for a lid, a drawer or a button. If the object goes to a fixed place (put down, pour out), set mark 2 where the arm gets there.'
                  : `Follows the found object until ${heldMark?.toFixed(1) ?? '…'} s, then the offset fades out; from ${fixedMark.toFixed(1)} s the arm moves exactly as in the demo.`}</p>
                {fixedMark !== null && exportHeld != null && exportDetected?.held != null && exportHeld < exportDetected.held - 0.05 && <p className="prompt-warning">⚠ The gripper only holds the object at {exportDetected.held.toFixed(1)} s: with an earlier mark 1 the arm starts to leave the found object before it is grasped.</p>}
              </div>
            </div>
            <div className="modal-side">
              <figure className="modal-reference"><img src={reference.image} alt="Reference frame with mask" /><figcaption>Reference frame at {selectedDemoStart.toFixed(2)} s · the search looks for this view; the actions start here</figcaption></figure>
              <div className="modal-fields">
                <label>End of the action (s)<input type="number" min={selectedDemoStart + 0.1} max={exportInfo.durationS} step="0.1" value={Number(exportEnd.toFixed(2))} onChange={e => setExportEnd(Number(e.target.value))} /><small>optional: earlier than the episode end ({exportInfo.durationS.toFixed(1)} s)</small></label>
                <label>Mask IoU ≥<input type="number" min="0" max="1" step="0.05" value={minIou} onChange={e => setMinIou(Number(e.target.value))} /></label>
                <label>LPIPS ≤<input type="number" min="0.001" max="10" step="0.01" value={threshold} onChange={e => setThreshold(Number(e.target.value))} /></label>
                <label>Size error ≤<input type="number" min="0" max="1" step="0.02" value={maxScaleError} onChange={e => setMaxScaleError(Number(e.target.value))} /></label>
                <label>XYZ radius (cm)<input type="number" min="0.5" max="30" step="0.5" value={radiusCm} onChange={e => setRadiusCm(Number(e.target.value))} /></label>
                <label>Roll ± (°)<input type="number" min="0" max="90" step="1" value={maxRollDeg} onChange={e => setMaxRollDeg(Number(e.target.value))} /></label>
                <label>Package name<input value={exportName} onChange={e => setExportName(e.target.value)} placeholder="Package name" /></label>
              </div>
            </div>
          </div>
          {error && <p className="error">{error}</p>}
          <div className="modal-actions"><Gate reason={exportBusy ? 'The export is running' : ''}><button className="ghost" onClick={() => setExportOpen(false)}>Cancel</button></Gate><Gate reason={(exportBusy ? 'The export is running' : '') || (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$/.test(exportName.trim()) ? 'Package name: letters, digits, . _ - (up to 80, starting with a letter or digit)' : '') || (exportEnd <= selectedDemoStart ? 'The end must be after the reference frame' : '') || marksProblem} show><button onClick={() => void exportPackage()}>{exportBusy ? 'Exporting …' : `Export "${exportName.trim() || '…'}"`}</button></Gate></div>
        </div>
      </div>}
    </main>
  </div>
}
