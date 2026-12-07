import { useEffect, useRef, useState } from 'react'

type ObjectInfo = {
  x: number; y: number; width: number; height: number
  areaPx: number; areaPercent: number; centerX: number; centerY: number
  confidence: number | null; touchesBorder?: boolean; borderContactFraction?: number
}
type Analysis = {
  image: string; maskOverlay: string | null; normalized: string | null; width: number; height: number
  object: ObjectInfo | null; prompt: string; source?: string | null; datasetKey?: string
  demoStartS?: number; episodeIndex?: number; packageName?: string; packageEndS?: number
  comparison?: { scaleRatio: number; depthDirection: string; lpips: number | null; distance: number | null; iou: number | null; centerDx: number; centerDy: number; centerDistance: number; objectClipped?: boolean; borderContactFraction?: number; referenceSize?: string; liveSize?: string; resolutionMismatch?: boolean } | null
}
type ActionPackage = { name: string; prompt: string; dataset: string; episodeIndex: number; referenceS: number; endS: number; actionCount: number; robotType: string | null }
type DemoInfo = { name: string; fps: number; durationS: number; episodeIndex: number; totalEpisodes: number; videoStartS: number }
type DemoMatch = DemoInfo & { datasetKey: string }
type SearchResult = YoloeWarning & { matched: boolean; stopReason?: string | null; bestDistance: number | null; bestPositionM: number[]; bestMetrics: Analysis['comparison']; lastPhase: string; trials: number; matchReady: boolean; motionRecoveryRequired?: boolean; trialDetails?: { rollDeg: number | null; phase: string; metrics: Analysis['comparison'] }[] }
type YoloeWarning = { yoloeMissStreak?: number; yoloeMissStreakMax?: number; yoloeConfidence?: number | null; yoloeMissWarningFrames?: number }
type SearchProgress = { active: boolean; sequence: number; analysis: Analysis | null } & YoloeWarning
// Below this YOLOE confidence the prompt probably does not describe the object well.
const LOW_CONFIDENCE = 0.25
type SavedConfig = {
  robotMode: 'hardware' | 'gazebo'; robotPort: string; gazeboUrl: string
  datasetKey: string; episodeIndex: number; referenceTime: number; demoEnd: number
  videoSelection: 'dataset' | 'url' | 'local'; videoUrlInput: string
  prompt: string; cameraIndex: number; cameraEnabled: boolean; threshold: number; minIou: number
  maxScaleError: number; radiusCm: number; maxRollDeg: number
}
const CONFIG_KEY = 'oneshot-last-configuration-v1'
function readSavedConfig(): SavedConfig | null {
  try { return JSON.parse(localStorage.getItem(CONFIG_KEY) || 'null') as SavedConfig | null }
  catch { return null }
}
const savedAtStartup = readSavedConfig()

async function readJson(response: Response) {
  const raw = await response.text()
  let body: any = {}
  let parsed = false
  try { body = raw ? JSON.parse(raw) : {}; parsed = true }
  catch { /* FastAPI or the proxy may return plain text for an internal error. */ }
  if (!response.ok) {
    const detail = typeof body?.detail === 'string' ? body.detail : raw.trim().slice(0, 300)
    throw new Error(`HTTP ${response.status}: ${detail || 'Anfrage fehlgeschlagen'}`)
  }
  if (!parsed) throw new Error('Server lieferte keine gültige JSON-Antwort')
  return body
}

async function requestJson(url: string, options: RequestInit = {}, timeoutMs = 10000) {
  const controller = new AbortController()
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs)
  try { return await readJson(await fetch(url, { ...options, signal: controller.signal })) }
  catch (error) {
    if (controller.signal.aborted) throw new Error(`${url}: keine Antwort innerhalb von ${Math.round(timeoutMs / 1000)} s`)
    throw error
  } finally { window.clearTimeout(timeout) }
}

function Metrics({ data }: { data: Analysis | null }) {
  if (!data) return <div className="metrics muted">Noch kein Bild</div>
  if (!data.object) return <div className="metrics muted">Keine Objektmessung · Segmentierung aus oder kein Objekt erkannt</div>
  const o = data.object
  return <div className="metrics">
    <span><b>{o.width} × {o.height}</b><small>Bounding Box · px</small></span>
    <span><b>{o.areaPx.toLocaleString('de-DE')}</b><small>Objektfläche · px²</small></span>
    <span><b>{o.areaPercent.toFixed(2)} %</b><small>Bildfläche · Konfidenz {o.confidence == null ? '—' : o.confidence.toFixed(2)}</small></span>
  </div>
}

function ReferenceConfidence({ data }: { data: Analysis }) {
  const confidence = data.object?.confidence
  if (confidence == null) return <p className="reference-confidence">Erkennung: {data.source ?? 'Maske'} · keine YOLOE-Konfidenz</p>
  const low = confidence < LOW_CONFIDENCE
  return <p className={`reference-confidence${low ? ' low' : ''}`}>
    YOLOE-Konfidenz im Referenzframe: <b>{confidence.toFixed(2)}</b> · Prompt „{data.prompt}“
    {low ? ` · niedrig: Während der Suche wird das Objekt wahrscheinlich oft nicht erkannt. Prompt genauer formulieren (z. B. „spray bottle“ statt „spray“).` : ' · passt'}
  </p>
}

export default function App() {
  const [reference, setReference] = useState<Analysis | null>(null)
  const [live, setLive] = useState<Analysis | null>(null)
  const [refSeg, setRefSeg] = useState(true)
  const [liveSeg, setLiveSeg] = useState(true)
  const [sam2Enabled, setSam2Enabled] = useState(true)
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
  const [datasetKey, setDatasetKey] = useState(savedAtStartup?.datasetKey ?? 'tele-test')
  // Not saved on purpose: after every reload the collision check is on again.
  const [checkCollisions, setCheckCollisions] = useState(true)
  const [datasets, setDatasets] = useState<{ key: string; label: string }[]>([{ key: 'tele-test', label: 'tele-test' }])
  const [robotMode, setRobotMode] = useState<'hardware' | 'gazebo'>(savedAtStartup?.robotMode ?? 'hardware')
  const [gazeboUrl, setGazeboUrl] = useState(savedAtStartup?.gazeboUrl ?? 'http://127.0.0.1:8765')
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
  const [matchReady, setMatchReady] = useState(false)
  const [searchResult, setSearchResult] = useState<SearchResult | null>(null)
  const [actionMessage, setActionMessage] = useState('')
  const [robotError, setRobotError] = useState('')
  const [cameraIndex, setCameraIndex] = useState(savedAtStartup?.cameraIndex ?? 0)
  const [cameraActive, setCameraActive] = useState(false)
  const [smoothPreview, setSmoothPreview] = useState(true)
  const [streamRevision, setStreamRevision] = useState(0)
  const [sourceMode, setSourceMode] = useState<'camera' | 'video'>('camera')
  const [liveVideoUrl, setLiveVideoUrl] = useState<string | null>(null)
  const [liveVideoName, setLiveVideoName] = useState('')
  const [videoSeeded, setVideoSeeded] = useState(false)
  const [videoBusy, setVideoBusy] = useState(false)
  const [videoAuto, setVideoAuto] = useState(false)
  const [videoPosition, setVideoPosition] = useState(0)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [liveError, setLiveError] = useState('')
  const videoRef = useRef<HTMLVideoElement>(null)
  const liveVideoRef = useRef<HTMLVideoElement>(null)
  const videoPositionRef = useRef(0)
  const videoBusyRef = useRef(false)
  const videoAutoRef = useRef(false)
  const videoLastRequestRef = useRef(0)
  const programmaticSeekRef = useRef(false)
  const referenceBlob = useRef<Blob | null>(null)
  const referenceDemoStart = useRef<number | null>(null)
  const referenceEpisodeIndex = useRef<number | null>(null)
  const episodeRequestId = useRef(0)
  const requestInFlight = useRef(false)
  const robotBusy = searchBusy || executeBusy || initialPoseBusy || cubeBusy || reconnectBusy

  useEffect(() => {
    refreshPackages()
    fetch('/api/demo/datasets').then(readJson).then((data: { datasets: { key: string; label: string }[] }) => { if (data.datasets.length) setDatasets(data.datasets) }).catch(() => {})
    fetch('/api/status').then(readJson).then(status => { setSegmentationLabel(status.segmentation ?? ''); if (!savedAtStartup || status.robotConnected) setCameraIndex(status.cameraIndex); setRobotConnected(status.robotConnected); setMatchReady(status.matchReady); if (!savedAtStartup || status.robotConnected) setRobotMode(status.robotMode); setDatasetKey(current => current === 'tele-test' && !savedAtStartup ? status.datasetKey : current); setRobotPort(current => current || status.defaultFollowerPort); if (status.robotConnected) { setSourceMode('camera'); setCameraActive(true) } }).catch(() => {})
    fetch('/api/reference').then(readJson).then(async (loaded: Analysis) => {
      setReference(loaded); setShowReferencePreview(true); setPrompt(loaded.prompt); setActivePrompt(loaded.prompt)
      if (loaded.packageName) { applyPackageReference(loaded); return }
      const key = loaded.datasetKey ?? 'tele-test'
      if (loaded.demoStartS != null) { setDatasetKey(key); setSelectedDemoStart(loaded.demoStartS); setSelectedDemoEpisodeIndex(loaded.episodeIndex ?? 0); setReferenceTime(loaded.demoStartS) }
      const info = await readJson(await fetch(`/api/demo/info?dataset_key=${encodeURIComponent(key)}&episode_index=${loaded.episodeIndex ?? 0}`)) as DemoInfo
      setDemoInfo(info); setEpisodeIndex(info.episodeIndex)
      if (loaded.demoStartS != null) { setIsDemoVideo(true); setVideoUrl(`/api/demo/video?dataset_key=${encodeURIComponent(key)}&episode_index=${info.episodeIndex}`); setVideoName(`${info.name} · Episode ${info.episodeIndex}`); setDemoEnd(key === 'ros-pai-cube' ? Math.min(6, info.durationS) : info.durationS) }
    }).catch(() => { fetch('/api/demo/info?episode_index=0').then(readJson).then((info: DemoInfo) => setDemoInfo(info)).catch(() => {}) })
  }, [])

  useEffect(() => () => { if (videoUrl?.startsWith('blob:')) URL.revokeObjectURL(videoUrl) }, [videoUrl])
  useEffect(() => () => { if (liveVideoUrl) URL.revokeObjectURL(liveVideoUrl) }, [liveVideoUrl])

  useEffect(() => {
    const config: SavedConfig = { robotMode, robotPort, gazeboUrl, datasetKey, episodeIndex,
      referenceTime, demoEnd, videoSelection, videoUrlInput, prompt: activePrompt,
      cameraIndex, cameraEnabled: cameraActive, threshold, minIou, maxScaleError, radiusCm, maxRollDeg }
    localStorage.setItem(CONFIG_KEY, JSON.stringify(config))
  }, [robotMode, robotPort, gazeboUrl, datasetKey, episodeIndex, referenceTime, demoEnd,
      videoSelection, videoUrlInput, activePrompt, cameraIndex, cameraActive, threshold, minIou,
      maxScaleError, radiusCm, maxRollDeg])

  useEffect(() => {
    if (selectedDemoStart === null || selectedDemoEpisodeIndex === null || demoEnd <= selectedDemoStart) { setActionCount(null); return }
    let cancelled = false
    const timer = window.setTimeout(() => {
      const query = new URLSearchParams({ start_s: String(selectedDemoStart), end_s: String(demoEnd), episode_index: String(selectedDemoEpisodeIndex), dataset_key: reference?.packageName ? reference.datasetKey ?? datasetKey : datasetKey })
      fetch(`/api/demo/actions?${query}`).then(readJson).then(data => { if (!cancelled) setActionCount(data.count) })
        .catch(() => { if (!cancelled) setActionCount(null) })
    }, 250)
    return () => { cancelled = true; window.clearTimeout(timer) }
  }, [selectedDemoStart, selectedDemoEpisodeIndex, demoEnd, datasetKey, reference?.packageName, reference?.datasetKey])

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
        const query = new URLSearchParams({ segment: String(liveSeg), prompt: activePrompt, sam2: String(sam2Enabled) })
        const response = await fetch(`/api/live-frame?${query}`, { cache: 'no-store' })
        const data = await readJson(response) as Analysis
        if (!cancelled) { setLive(data); setLiveError('') }
      } catch (e) {
        if (!cancelled) setLiveError((e as Error).message)
      } finally {
        requestInFlight.current = false
        if (!cancelled) {
          const period = liveSeg && sam2Enabled ? 1000 : liveSeg ? 1500 : 250
          timer = window.setTimeout(poll, Math.max(0, period - (performance.now() - started)))
        }
      }
    }
    void poll()
    return () => { cancelled = true; window.clearTimeout(timer) }
  }, [cameraActive, sourceMode, liveSeg, sam2Enabled, activePrompt, robotBusy])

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

  const resetVideoTracking = () => {
    videoAutoRef.current = false
    setVideoAuto(false)
    setVideoSeeded(false)
    setLive(null)
    videoLastRequestRef.current = 0
  }

  const chooseLiveVideo = (file: File | undefined) => {
    if (!file) return
    resetVideoTracking()
    setLiveVideoUrl(URL.createObjectURL(file))
    setLiveVideoName(file.name)
    videoPositionRef.current = 0
    setVideoPosition(0)
  }

  const videoBlob = async (video: HTMLVideoElement): Promise<Blob> => {
    if (!video.videoWidth) throw new Error('Video ist noch nicht geladen')
    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth; canvas.height = video.videoHeight
    canvas.getContext('2d')!.drawImage(video, 0, 0)
    const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.9))
    if (!blob) throw new Error('Videoframe konnte nicht gelesen werden')
    return blob
  }

  const startVideoTracking = async () => {
    const video = liveVideoRef.current
    if (!video) return
    video.pause()
    resetVideoTracking()
    try {
      const blob = await videoBlob(video)
      videoPositionRef.current = video.currentTime
      setVideoPosition(video.currentTime)
      await processVideoFrame(blob, { start: true, autoSeed: true })
    } catch (e) { setLiveError((e as Error).message) }
  }

  const processVideoFrame = async (blob: Blob, options: { start?: boolean; autoSeed?: boolean } = {}) => {
    if (videoBusyRef.current) return false
    videoBusyRef.current = true
    setVideoBusy(true); setLiveError('')
    try {
      const wait = Math.max(0, 1000 - (performance.now() - videoLastRequestRef.current))
      if (wait) await new Promise(resolve => window.setTimeout(resolve, wait))
      videoLastRequestRef.current = performance.now()
      const form = new FormData()
      form.append('file', blob, 'video-frame.jpg')
      form.append('prompt', activePrompt)
      form.append('segment', String(liveSeg))
      form.append('sam2', String(sam2Enabled))
      form.append('start', String(options.start ?? false))
      form.append('autoSeed', String(options.autoSeed ?? false))
      const response = await fetch('/api/video-frame', { method: 'POST', body: form })
      const data = await readJson(response) as Analysis
      setLive(data)
      if (options.start) setVideoSeeded(true)
      return true
    } catch (e) { setLiveError((e as Error).message); return false }
    finally { videoBusyRef.current = false; setVideoBusy(false) }
  }

  const stepVideo = async (): Promise<boolean> => {
    const video = liveVideoRef.current
    if (!video || (!videoSeeded && liveSeg && sam2Enabled)) return false
    const target = videoPositionRef.current + 1
    if (!Number.isFinite(video.duration) || target >= video.duration) return false
    try {
      await new Promise<void>((resolve, reject) => {
        programmaticSeekRef.current = true
        const timeout = window.setTimeout(() => { video.removeEventListener('seeked', done); programmaticSeekRef.current = false; reject(new Error('Video konnte nicht vorgespult werden')) }, 5000)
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
    if (!videoSeeded && liveSeg && sam2Enabled) { setLiveError('Zuerst Tracking mit YOLOE starten.'); return }
    videoAutoRef.current = true; setVideoAuto(true)
    void (async () => {
      while (videoAutoRef.current && await stepVideo()) { /* one video second per processed frame */ }
      videoAutoRef.current = false; setVideoAuto(false)
    })()
  }

  const submitReference = async (blob: Blob, segment: boolean, objectPrompt = activePrompt, demoStart: number | null = referenceDemoStart.current, demoEpisode: number | null = referenceEpisodeIndex.current) => {
    setBusy(true); setError('')
    setSelectedDemoStart(null); setSelectedDemoEpisodeIndex(null); setReference(null); setSearchResult(null); setMatchReady(false); setActionMessage('')
    referenceBlob.current = blob
    referenceDemoStart.current = demoStart
    referenceEpisodeIndex.current = demoEpisode
    try {
      const form = new FormData()
      form.append('file', blob, 'reference.png')
      form.append('segment', String(segment))
      form.append('prompt', objectPrompt)
      if (demoStart !== null && segment) {
        form.append('datasetKey', datasetKey)
        form.append('demoStartS', String(demoStart))
        form.append('episodeIndex', String(demoEpisode ?? 0))
      }
      const response = await fetch('/api/reference', { method: 'POST', body: form })
      setReference(await readJson(response) as Analysis)
      setSelectedDemoStart(demoStart !== null && segment ? demoStart : null)
      setSelectedDemoEpisodeIndex(demoStart !== null && segment ? demoEpisode ?? 0 : null)
      setSearchResult(null)
      return true
    } catch (e) { setError((e as Error).message); return false }
    finally { setBusy(false) }
  }

  function refreshPackages() {
    fetch('/api/action-packages').then(readJson).then((data: { directory: string; packages: ActionPackage[] }) => {
      setPackages(data.packages); setPackagesDir(data.directory)
      setPackageChoice(current => current || data.packages[0]?.name || '')
    }).catch(() => {})
  }

  function applyPackageReference(loaded: Analysis) {
    setReference(loaded); setShowReferencePreview(true); setPrompt(loaded.prompt); setActivePrompt(loaded.prompt)
    setSelectedDemoStart(loaded.demoStartS ?? null); setSelectedDemoEpisodeIndex(loaded.episodeIndex ?? 0)
    setReferenceTime(loaded.demoStartS ?? 0)
    if (loaded.packageEndS != null) setDemoEnd(loaded.packageEndS)
    if (loaded.packageName) setPackageChoice(loaded.packageName)
  }

  const loadPackage = async () => {
    if (!packageChoice) return
    setBusy(true); setError(''); setSearchResult(null); setMatchReady(false); setActionMessage('')
    try {
      applyPackageReference(await requestJson(`/api/action-packages/${encodeURIComponent(packageChoice)}/load`, { method: 'POST' }) as Analysis)
    } catch (e) { setError((e as Error).message) }
    finally { setBusy(false) }
  }

  const chooseImages = (files: FileList | null) => {
    if (!files?.length) return
    const selected = Array.from(files).filter(file => file.type.startsWith('image/'))
    if (!selected.length) return
    setVideoUrl(null); setVideoName('')
    setVideoSelection('local')
    setShowReferencePreview(true)
    setIsDemoVideo(false); setSelectedDemoStart(null); setSelectedDemoEpisodeIndex(null); setMatchReady(false); referenceDemoStart.current = null; referenceEpisodeIndex.current = null
    setImages(selected); setSelectedImage(0)
    void submitReference(selected[0], refSeg, activePrompt, null, null)
  }

  const activateExternalVideo = (url: string, name: string, matches: DemoMatch[] = []) => {
    const match = matches.find(item => item.datasetKey === datasetKey && item.episodeIndex === episodeIndex) ?? matches[0]
    setImages([])
    setReference(null); setShowReferencePreview(false)
    referenceBlob.current = null
    setIsDemoVideo(!!match); setSelectedDemoStart(null); setSelectedDemoEpisodeIndex(null); setMatchReady(false); referenceDemoStart.current = null; referenceEpisodeIndex.current = null
    if (match) {
      setDatasetKey(match.datasetKey); setDemoInfo(match); setEpisodeIndex(match.episodeIndex)
      setReferenceTime(match.datasetKey === 'gazebo-demo' ? 1 : match.datasetKey === 'ros-pai-cube' ? 3 : match.datasetKey === 'tele-test' && match.episodeIndex === 0 ? Math.min(8.67, match.durationS) : 0)
      setDemoEnd(match.datasetKey === 'ros-pai-cube' ? Math.min(6, match.durationS) : match.datasetKey === 'tele-test' ? Math.min(35, match.durationS) : match.durationS)
    }
    setSearchResult(null); setActionMessage('')
    setVideoUrl(url)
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
    if (!url) { setError('Bitte eine Video-URL eingeben'); return }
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

  const loadDatasetEpisode = async (index: number, showVideo: boolean, key = datasetKey, preserveReference = false) => {
    const requestId = ++episodeRequestId.current
    setDatasetKey(key)
    if (key === 'gazebo-demo') { setPrompt('red cylinder'); setActivePrompt('red cylinder') }
    if (key === 'ros-pai-cube') { setPrompt('orange cube'); setActivePrompt('orange cube') }
    setEpisodeIndex(index); setError('')
    if (showVideo && !preserveReference) {
      setSelectedDemoStart(null); setSelectedDemoEpisodeIndex(null); setMatchReady(false)
      setReference(null); referenceDemoStart.current = null; referenceEpisodeIndex.current = null
    }
    try {
      const query = new URLSearchParams({ episode_index: String(index), dataset_key: key })
      const info = await readJson(await fetch(`/api/demo/info?${query}`)) as DemoInfo
      if (requestId !== episodeRequestId.current) return
      setDemoInfo(info)
      if (!showVideo) return
      setImages([])
      referenceDemoStart.current = null; referenceEpisodeIndex.current = null; referenceBlob.current = null
      setShowReferencePreview(false)
      setIsDemoVideo(true)
      setVideoSelection('dataset')
      setReferenceTime(key === 'gazebo-demo' ? 1 : key === 'ros-pai-cube' ? 3 : key === 'tele-test' && index === 0 ? Math.min(8.67, info.durationS) : 0)
      setVideoUrl(`/api/demo/video?${query}`)
      setVideoName(`${info.name} · Episode ${index}`)
      setDemoEnd(key === 'ros-pai-cube' ? Math.min(6, info.durationS) : key === 'tele-test' ? Math.min(35, info.durationS) : info.durationS)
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

  const captureVideoFrame = async () => {
    const video = videoRef.current
    if (!video || !video.videoWidth) { setError('Video ist noch nicht geladen'); return }
    video.pause()
    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth; canvas.height = video.videoHeight
    canvas.getContext('2d')!.drawImage(video, 0, 0)
    const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/png'))
    const demoStart = isDemoVideo && demoInfo ? video.currentTime - demoInfo.videoStartS : null
    if (blob && await submitReference(blob, refSeg, activePrompt, demoStart, isDemoVideo ? episodeIndex : null)) setShowReferencePreview(true)
  }

  const connectRobot = async (settings = { port: robotPort, mode: robotMode, gazebo_url: gazeboUrl }, selectedCameraIndex = cameraIndex) => {
    setRobotError('')
    try {
      await requestJson('/api/robot/connect', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(settings) }, 90000)
      setRobotConnected(true)
      setMatchReady(false)
      let cameraReady = settings.mode === 'gazebo'
      if (settings.mode === 'hardware') {
        try {
          await requestJson('/api/camera/source', { method: 'POST',
            headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ index: selectedCameraIndex }) }, 15000)
          setLiveError('')
          cameraReady = true
        } catch (e) { setLiveError((e as Error).message) }
      }
      setSourceMode('camera'); setCameraActive(cameraReady); setLive(null)
      return true
    } catch (e) { setRobotError((e as Error).message); return false }
  }

  const restoreAndReconnect = async () => {
    const config = readSavedConfig()
    if (!config) { setRobotError('Noch keine gespeicherte Konfiguration vorhanden'); return }
    setReconnectBusy(true); setRobotError(''); setReconnectStage('Prüfe Roboterstatus …')
    try {
      let status = await requestJson('/api/status', {}, 5000) as { robotConnected: boolean; robotTaskBusy: boolean; defaultFollowerPort: string }
      if (status.robotTaskBusy) {
        setReconnectStage('Stoppe laufende Roboteraufgabe …')
        await requestJson('/api/robot/stop', { method: 'POST' }, 5000)
        for (let attempt = 0; attempt < 120 && status.robotTaskBusy; attempt++) {
          setReconnectStage(`Warte auf Roboteraufgabe … ${Math.ceil((120 - attempt) / 4)} s`)
          await new Promise(resolve => window.setTimeout(resolve, 250))
          status = await requestJson('/api/status', {}, 5000)
        }
        if (status.robotTaskBusy) throw new Error('Laufende Roboteraufgabe konnte innerhalb von 30 Sekunden nicht gestoppt werden')
      }
      if (status.robotConnected) {
        setReconnectStage('Trenne bisherige Verbindung …')
        await requestJson('/api/robot/disconnect', { method: 'POST' }, 15000)
        setRobotConnected(false); setMatchReady(false)
      }
      const port = config.robotPort || status.defaultFollowerPort
      setRobotMode(config.robotMode); setRobotPort(port); setGazeboUrl(config.gazeboUrl)
      setThreshold(config.threshold); setMinIou(config.minIou)
      setMaxScaleError(config.maxScaleError); setRadiusCm(config.radiusCm); setMaxRollDeg(config.maxRollDeg)
      setPrompt(config.prompt); setActivePrompt(config.prompt); setCameraIndex(config.cameraIndex)
      setVideoUrlInput(config.videoUrlInput); setDemoEnd(config.demoEnd)
      setReconnectStage('Verbinde Roboter und Kamera …')
      const connected = await connectRobot({ port, mode: config.robotMode, gazebo_url: config.gazeboUrl }, config.cameraIndex)
      if (!connected) return
      setReconnectStage('Verbindung steht · lade Video …')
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
            setError('Lokale Videodateien müssen nach einem Browser-Neustart erneut ausgewählt werden.')
          }
          setReferenceTime(config.referenceTime)
        } finally { setReconnectStage('') }
      })()
    } catch (e) { setRobotError((e as Error).message); setReconnectStage('') }
    finally { setReconnectBusy(false) }
  }

  const disconnectRobot = async () => {
    setRobotError('')
    try {
      await readJson(await fetch('/api/robot/disconnect', { method: 'POST' }))
      setRobotConnected(false)
      setMatchReady(false)
      if (robotMode === 'gazebo') { setCameraActive(false); setLive(null) }
    } catch (e) { setRobotError((e as Error).message) }
  }

  const searchPose = async () => {
    setRobotError(''); setSearchResult(null); setMatchReady(false); setActionMessage(''); setSearchMeasurementCount(0); setYoloeWarning(null); setSearchBusy(true)
    try {
      const result = await readJson(await fetch('/api/robot/search', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ threshold, min_iou: minIou, max_scale_error: maxScaleError, radius_cm: radiusCm, max_roll_deg: maxRollDeg }),
      })) as SearchResult
      setSearchResult(result)
      setYoloeWarning(result)
      setMatchReady(result.matchReady)
    } catch (e) {
      setRobotError((e as Error).message)
    }
    finally { setSearchBusy(false) }
  }

  const loadReferencePose = async () => {
    setRobotError(''); setInitialPoseBusy(true); setMatchReady(false); setSearchResult(null)
    try {
      const result = await readJson(await fetch('/api/robot/reference-pose', { method: 'POST' })) as { cubeReset?: boolean }
      setActionMessage(result.cubeReset ? 'Referenzpose geladen · Würfel auf die Pose der Gazebo-Welt zurückgesetzt' : 'Referenzpose geladen')
    } catch (e) { setRobotError((e as Error).message) }
    finally { setInitialPoseBusy(false) }
  }

  const randomizeCube = async () => {
    setRobotError(''); setCubeBusy(true)
    try {
      const result = await readJson(await fetch('/api/robot/sim/randomize-cube', { method: 'POST' })) as { offsetXCm: number; offsetYCm: number }
      setMatchReady(false); setSearchResult(null)
      setActionMessage(`Würfel versetzt: X ${result.offsetXCm >= 0 ? '+' : ''}${result.offsetXCm.toFixed(1)} cm, Y ${result.offsetYCm >= 0 ? '+' : ''}${result.offsetYCm.toFixed(1)} cm · Pose erneut suchen`)
    } catch (e) { setRobotError((e as Error).message) }
    finally { setCubeBusy(false) }
  }

  const executeAction = async () => {
    setRobotError(''); setActionMessage(''); setExecuteBusy(true)
    try {
      const result = await readJson(await fetch('/api/robot/execute', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ end_s: demoEnd, check_collisions: checkCollisions }),
      })) as { actionsSent: number; fromMatchedPose?: boolean; ignoredCollisions?: { pair: string; firstAction: number }[] }
      setMatchReady(false)
      const ignored = result.ignoredCollisions?.length ? ` · Kollisionsprüfung aus, ignoriert: ${result.ignoredCollisions.map(item => `${item.pair} ab Aktion ${item.firstAction}`).join(', ')}` : ''
      setActionMessage(`${result.actionsSent} Gelenkaktionen ausgeführt${result.fromMatchedPose ? '' : ' · ab aktueller Pose ohne Suchtreffer'}${ignored}`)
    } catch (e) {
      setRobotError((e as Error).message)
      fetch('/api/status').then(readJson).then(status => setMatchReady(status.matchReady)).catch(() => setMatchReady(false))
    } finally { setExecuteBusy(false) }
  }

  const stopRobotTask = async () => {
    try { await readJson(await fetch('/api/robot/stop', { method: 'POST' })) }
    catch (e) { setRobotError((e as Error).message) }
  }

  const changeRefSeg = (enabled: boolean) => {
    setRefSeg(enabled)
    if (referenceBlob.current) void submitReference(referenceBlob.current, enabled)
  }

  const applyPrompt = () => {
    const next = prompt.trim()
    if (!next) { setError('Bitte ein Objekt beschreiben.'); return }
    setActivePrompt(next)
    setLive(null)
    resetVideoTracking()
    if (referenceBlob.current) void submitReference(referenceBlob.current, refSeg, next)
  }

  const applyCamera = async () => {
    if (robotConnected && robotMode === 'gazebo') return
    setLiveError(''); setLive(null)
    try {
      const response = await fetch('/api/camera/source', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ index: cameraIndex }),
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
      resetVideoTracking()
      if (robotConnected && robotMode === 'gazebo') setCameraActive(true)
    }
  }

  const comparison = live?.comparison
  const sizeSimilarity = comparison ? 100 * Math.min(comparison.scaleRatio, 1 / comparison.scaleRatio) : null

  return <div className="app">
    <header className="topbar">
      <div className="brand"><span className="brand-mark">◉</span><span>OneShot <em>/ Visual Compare</em></span></div>
      <div className="status"><i className={(sourceMode === 'video' ? !!liveVideoUrl : cameraActive) && !liveError ? 'on' : ''} />{sourceMode === 'video' ? liveVideoUrl ? 'Video geladen' : 'Kein Video' : cameraActive && !liveError ? robotMode === 'gazebo' ? 'Gazebo aktiv' : 'Kamera aktiv' : 'Kamera nicht verbunden'}</div>
    </header>

    <main>
      <div className="intro"><div><p className="eyebrow">VISUAL SERVOING · EXPERIMENT</p><h1>Referenz und Liveansicht</h1><p>Wähle einen Trainingsframe und vergleiche ihn mit der SO-101-Kamera oder einem Testvideo.</p></div></div>

      <section className="prompt-bar" aria-label="Objekt und Roboterparameter">
        <div className="settings-row">
          <label htmlFor="object-prompt">Objektbeschreibung</label>
          <input id="object-prompt" value={prompt} onChange={e => setPrompt(e.target.value)} onKeyDown={e => { if (e.key === 'Enter') applyPrompt() }} placeholder="z. B. spray bottle" disabled={robotBusy} />
          <button onClick={applyPrompt} disabled={robotBusy}>Objekt übernehmen</button>
          <small>Englischer Begriff · YOLOE Nano</small>
        </div>
        <div className="settings-row">
          <label htmlFor="robot-mode">Roboter</label>
          <select id="robot-mode" value={robotMode} onChange={e => setRobotMode(e.target.value as 'hardware' | 'gazebo')} disabled={robotConnected || robotBusy}><option value="hardware">SO-101 Follower</option><option value="gazebo">Gazebo / ROS 2</option></select>
          {robotMode === 'gazebo' ? <><label htmlFor="gazebo-url">Bridge-URL</label><input id="gazebo-url" className="port-input" value={gazeboUrl} onChange={e => setGazeboUrl(e.target.value)} disabled={robotConnected || robotBusy} /></> : <><label htmlFor="robot-port">Follower-Port</label><input id="robot-port" className="port-input" value={robotPort} onChange={e => setRobotPort(e.target.value)} placeholder="/dev/tty.usbmodem…" disabled={robotConnected || robotBusy} /></>}
          <button onClick={() => void connectRobot()} disabled={robotConnected || robotBusy}>Verbinden</button>
          <button className="ghost" onClick={() => void disconnectRobot()} disabled={!robotConnected || robotBusy}>Trennen</button>
          <button className="ghost" onClick={() => void restoreAndReconnect()} disabled={robotBusy}>{reconnectBusy ? 'Verbinde erneut …' : 'Letzte Konfiguration laden & verbinden'}</button>
          {reconnectStage && <small role="status">{reconnectStage}</small>}
          <small>{robotConnected ? robotMode === 'gazebo' ? 'Gazebo verbunden' : 'Follower verbunden' : 'Nicht verbunden'}</small>
        </div>
        <div className="settings-row">
          <label htmlFor="search-threshold">LPIPS ≤</label>
          <input id="search-threshold" className="number-input" type="number" min="0.001" max="10" step="0.01" value={threshold} onChange={e => setThreshold(Number(e.target.value))} disabled={robotBusy} />
          <label htmlFor="search-iou">Masken-IoU ≥</label>
          <input id="search-iou" className="number-input" type="number" min="0" max="1" step="0.05" value={minIou} onChange={e => setMinIou(Number(e.target.value))} disabled={robotBusy} />
          <label htmlFor="search-scale">Größenfehler ≤</label>
          <input id="search-scale" className="number-input" type="number" min="0" max="1" step="0.02" value={maxScaleError} onChange={e => setMaxScaleError(Number(e.target.value))} disabled={robotBusy} />
          <label htmlFor="search-radius">XYZ-Radius (cm)</label>
          <input id="search-radius" className="number-input" type="number" min="0.5" max="30" step="0.5" value={radiusCm} onChange={e => setRadiusCm(Number(e.target.value))} disabled={robotBusy} />
          <label htmlFor="search-roll">Roll ± (°)</label>
          <input id="search-roll" className="number-input" type="number" min="0" max="90" step="1" value={maxRollDeg} onChange={e => setMaxRollDeg(Number(e.target.value))} disabled={robotBusy} />
          <label htmlFor="demo-end">Bewegung bis (s)</label>
          <input id="demo-end" className="number-input" type="number" min={selectedDemoStart ?? 0} max={reference?.packageEndS ?? demoInfo?.durationS} step="0.1" value={demoEnd} onChange={e => setDemoEnd(Number(e.target.value))} disabled={robotBusy} />
          <small>{selectedDemoStart === null ? 'Demonstrationsframe als Referenz wählen' : `Episode ${selectedDemoEpisodeIndex ?? 0} · Start ${selectedDemoStart.toFixed(2)} s${actionCount === null ? '' : ` · ${actionCount} Aktionen`}`}</small>
        </div>
        {robotError && <p className="error">{robotError}</p>}
      </section>

      <div className="workspace">
        <section className="panel">
          <div className="panel-heading"><div><span className="step">01</span><h2>Trainingsframe</h2></div><label className="switch-label"><input type="checkbox" checked={refSeg} onChange={e => changeRefSeg(e.target.checked)} /><span className="switch" />Segmentierung</label></div>
          <div className="toolbar">
            <label className="file-button">Bilder auswählen<input type="file" accept="image/*" multiple onChange={e => chooseImages(e.target.files)} /></label>
            <label className="file-button secondary">Video auswählen<input type="file" accept="video/*" onChange={e => void chooseVideo(e.target.files?.[0])} /></label>
            {urlBusy && <small>Video wird geladen und dem Datensatz zugeordnet …</small>}
            <label className="episode-select">Datensatz <select aria-label="Datensatz" value={datasetKey} onChange={e => void loadDatasetEpisode(0, true, e.target.value)} disabled={robotBusy}>{(datasets.some(item => item.key === datasetKey) ? datasets : [...datasets, { key: datasetKey, label: datasetKey }]).map(item => <option key={item.key} value={item.key}>{item.label}</option>)}</select></label>
            {demoInfo && <><label className="episode-select">Episode <select aria-label="Episodenindex" value={episodeIndex} onChange={e => void loadDatasetEpisode(Number(e.target.value), isDemoVideo)} disabled={robotBusy}>{Array.from({ length: demoInfo.totalEpisodes }, (_, index) => <option key={index} value={index}>{index}</option>)}</select></label><button className="ghost" onClick={() => void loadDatasetEpisode(episodeIndex, true)} disabled={robotBusy || demoInfo.episodeIndex !== episodeIndex}>Demo-Video laden</button></>}
          </div>
          <div className="video-url-row"><label htmlFor="action-package">Aktionspaket</label><select id="action-package" className="package-select" value={packageChoice} onChange={e => setPackageChoice(e.target.value)} onFocus={refreshPackages} disabled={robotBusy || busy || !packages.length}>{packages.length ? packages.map(item => <option key={item.name} value={item.name}>{item.name} · „{item.prompt}“ · {item.referenceS.toFixed(1)}–{item.endS.toFixed(1)} s · {item.actionCount} Aktionen</option>) : <option value="">Keine Pakete in {packagesDir || 'exports/'}</option>}</select><button onClick={() => void loadPackage()} disabled={!packageChoice || robotBusy || busy}>Paket laden</button></div>
          {reference?.packageName && <p className="reference-confidence">Referenz aus Aktionspaket „{reference.packageName}“ · ohne Video</p>}
          <div className="video-url-row"><label htmlFor="training-video-url">Video-URL</label><input id="training-video-url" type="url" value={videoUrlInput} onChange={e => setVideoUrlInput(e.target.value)} onKeyDown={e => { if (e.key === 'Enter') void openVideoUrl() }} placeholder="https://…/video.mp4" disabled={urlBusy} /><button onClick={() => void openVideoUrl()} disabled={urlBusy}>{urlBusy ? 'Lade Video …' : 'URL öffnen'}</button></div>
          {images.length > 0 && <div className="source-row"><span>{images.length} Trainingsbilder</span><select value={selectedImage} onChange={e => { const i = Number(e.target.value); setSelectedImage(i); void submitReference(images[i], refSeg) }}>{images.map((file, i) => <option key={`${file.name}-${i}`} value={i}>{i + 1}. {file.name}</option>)}</select></div>}
          <div className="toolbar source-tabs training-tabs"><button className={videoUrl && !showReferencePreview ? '' : 'ghost'} onClick={() => setShowReferencePreview(false)} disabled={!videoUrl}>Video</button><button className={showReferencePreview ? '' : 'ghost'} onClick={() => setShowReferencePreview(true)} disabled={!reference}>Referenzbild</button></div>
          {videoUrl && <div className="source-row"><span>{videoName}</span><button onClick={() => void captureVideoFrame()} disabled={busy || showReferencePreview}>Frame als Referenz übernehmen</button></div>}
          {videoUrl && <small className="video-link-status">{isDemoVideo ? `LeRobot-Episode ${episodeIndex} erkannt · Gelenkaktionen verfügbar` : 'Keine passende lokale LeRobot-Videodatei gefunden · Referenzpose und Aktionen benötigen die zugehörige Episode'}</small>}
          {videoUrl && isDemoVideo && !showReferencePreview && <div className="demo-time"><label>Startzeit (s) <input type="number" min="0" max={demoInfo?.durationS} step={1 / (demoInfo?.fps || 30)} value={referenceTime} onChange={e => { const t = Number(e.target.value); setReferenceTime(t); if (videoRef.current && demoInfo && Number.isFinite(t)) videoRef.current.currentTime = demoInfo.videoStartS + t }} /></label><span>Episode {episodeIndex} · gewählter Frame ist Referenz und Start der Aktionen.</span></div>}
          <div className="frame training-screen">
            {videoUrl && <video ref={videoRef} src={videoUrl} controls playsInline preload="metadata" style={{ display: showReferencePreview ? 'none' : 'block' }} onLoadedMetadata={e => { if (isDemoVideo && demoInfo) e.currentTarget.currentTime = demoInfo.videoStartS + referenceTime }} onTimeUpdate={e => syncDemoVideoTime(e.currentTarget)} onSeeked={e => syncDemoVideoTime(e.currentTarget)} onError={() => setError('Das Videoformat konnte im Browser nicht abgespielt werden')} />}
            {showReferencePreview && (reference ? <img src={reference.image} alt="Ausgewählter Trainingsframe" /> : <div className="placeholder"><div className="placeholder-icon">▧</div><strong>Kein Referenzframe</strong><span>Wähle Bilder oder ein Video aus.</span></div>)}
            {busy && <div className="loading">Analysiere Referenzbild …</div>}
          </div>
          <Metrics data={reference} />
          {reference?.object && <ReferenceConfidence data={reference} />}
          {reference?.normalized && <div className="normalized"><img src={reference.normalized} alt="Normiertes Referenzobjekt" /><span>Objekt auf weißem Hintergrund<br /><small>normiert für den Perspektivvergleich</small></span></div>}
          {error && <p className="error">{error}</p>}
        </section>

        <section className="panel">
          <div className="panel-heading"><div><span className="step">02</span><h2>{robotMode === 'gazebo' ? 'Gazebo-Ansicht' : 'SO-101 Ansicht'}</h2></div><label className="switch-label"><input type="checkbox" checked={liveSeg} onChange={e => { setLiveSeg(e.target.checked); if (sourceMode === 'video') resetVideoTracking() }} /><span className="switch" />Segmentierung</label></div>
          <div className="toolbar source-tabs"><button className={sourceMode === 'camera' ? '' : 'ghost'} onClick={() => switchSource('camera')}>Kamera</button><button className={sourceMode === 'video' ? '' : 'ghost'} onClick={() => switchSource('video')}>Video</button></div>
          {sourceMode === 'camera' ? robotMode === 'gazebo' ? <div className="toolbar camera-controls"><small>Simulierte Wrist-Kamera über die lokale ROS-2-Bridge</small><button className="ghost" onClick={() => { setCameraActive(false); setLive(null) }}>Pausieren</button><button onClick={() => setCameraActive(true)} disabled={!robotConnected || cameraActive}>Fortsetzen</button></div> : <div className="toolbar camera-controls"><label>Kameraindex <input type="number" min="0" max="20" value={cameraIndex} onChange={e => setCameraIndex(Number(e.target.value))} /></label><button onClick={applyCamera}>{cameraActive ? 'Neu verbinden' : 'Kamera verbinden'}</button><button className="ghost" onClick={() => { setCameraActive(false); setLive(null); void fetch('/api/camera/close', { method: 'POST' }) }}>Pausieren</button></div> : <>
            <div className="toolbar"><label className="file-button">Testvideo auswählen<input type="file" accept="video/*" onChange={e => chooseLiveVideo(e.target.files?.[0])} /></label>{liveVideoName && <small className="selected-file">{liveVideoName}</small>}</div>
            {liveVideoUrl && <div className="toolbar video-steps"><button onClick={() => void startVideoTracking()} disabled={videoBusy}>Tracking mit YOLOE starten</button><button className="ghost" onClick={() => void stepVideo()} disabled={videoBusy || videoAuto || (!videoSeeded && liveSeg && sam2Enabled)}>+1 s</button><button className="ghost" onClick={toggleVideoAuto} disabled={videoBusy && !videoAuto}>{videoAuto ? 'Stoppen' : 'Automatisch durchgehen'}</button><small>{videoPosition.toFixed(1)} s</small></div>}
          </>}
          <div className="toolbar"><label className="switch-label"><input type="checkbox" checked={sam2Enabled} onChange={e => { setSam2Enabled(e.target.checked); setLive(null); if (sourceMode === 'video') resetVideoTracking(); else void fetch('/api/tracking/reset', { method: 'POST' }) }} /><span className="switch" />SAM 2.1 Tiny · 1 Frame/s</label>{sourceMode === 'camera' && <label className="switch-label"><input type="checkbox" checked={smoothPreview} onChange={e => setSmoothPreview(e.target.checked)} /><span className="switch" />Flüssiges Video · Maske überlagert</label>}</div>
          <div className="live-stage">
            <div className="live-media">
              <div className="frame">{sourceMode === 'video' ? liveVideoUrl ? <div className="video-frame"><video ref={liveVideoRef} src={liveVideoUrl} controls playsInline preload="metadata" onSeeking={() => { if (!programmaticSeekRef.current) resetVideoTracking() }} onPlay={() => resetVideoTracking()} /><img className="mask-overlay" src={live?.maskOverlay ?? ''} alt="" style={{ display: live?.maskOverlay ? 'block' : 'none' }} /></div> : <div className="placeholder"><div className="placeholder-icon">▧</div><strong>Kein Testvideo</strong><span>Video auswählen und zum Startzeitpunkt springen.</span></div> : cameraActive ? smoothPreview ? <div className="video-frame"><img className="live-stream" src={`/api/live-stream?revision=${streamRevision}`} alt="Livevideo der SO-101" /><img className="mask-overlay" src={live?.maskOverlay ?? ''} alt="" style={{ display: live?.maskOverlay ? 'block' : 'none' }} /></div> : live ? <img src={live.image} alt="Verarbeiteter Kameraframe der SO-101" /> : <div className="placeholder"><div className="placeholder-icon">◉</div><strong>Warte auf Kamerabild …</strong></div> : <div className="placeholder"><div className="placeholder-icon">◉</div><strong>Kein Kamerabild</strong><span>Kameraindex wählen und verbinden.</span></div>}{videoBusy && <div className="loading">SAM 2 verarbeitet den Frame …</div>}</div>
              <div className="image-comparison">
                {searchBusy && <div><span>Suchmessung</span><strong>{searchMeasurementCount || '…'}</strong><small>Bild und Werte der letzten Suchmessung</small></div>}
                <div><span>Masken-IoU · Bildposition</span><strong>{comparison?.iou == null ? '—' : `${(100 * comparison.iou).toFixed(1)} %`}</strong><small>Treffer ab {(100 * minIou).toFixed(0)} %{comparison?.objectClipped ? ` · Randkontakt ${((comparison.borderContactFraction ?? 0) * 100).toFixed(0)} %` : ''}</small></div>
                <div><span>Schwerpunktdistanz</span><strong>{comparison == null ? '—' : `${(100 * comparison.centerDistance).toFixed(1)} %`}</strong><small>{comparison ? `Δx ${(100 * comparison.centerDx).toFixed(1)} %, Δy ${(100 * comparison.centerDy).toFixed(1)} % · Treffer ≤ 2,0 %` : 'Live / Referenz'}</small></div>
                <div><span>LPIPS · Perspektive</span><strong>{comparison?.lpips == null ? '—' : comparison.lpips.toFixed(4)}</strong><small>kleiner = ähnlicher</small></div>
                <div><span>Größenähnlichkeit</span><strong>{sizeSimilarity == null ? '—' : `${sizeSimilarity.toFixed(1)} %`}</strong><small>{comparison ? `${comparison.scaleRatio.toFixed(3)}× · Kamera ${comparison.depthDirection}` : 'Live / Referenz'}</small></div>
                <div><span>Bildabstand</span><strong>{comparison?.distance == null ? '—' : comparison.distance.toFixed(4)}</strong><small>LPIPS + 0,2 × Größenfehler</small></div>
              </div>
              {comparison?.resolutionMismatch && <p className="error">Kamerabild {comparison.liveSize} und Trainingsframe {comparison.referenceSize} haben unterschiedliche Seitenverhältnisse. Größe und Bildposition sind dann verzerrt; die Posensuche ist gesperrt.</p>}
            </div>
            <aside className="action-rail" aria-label="Roboteraktionen">
              <button className="ghost" onClick={() => void loadReferencePose()} disabled={!robotConnected || robotBusy}>{initialPoseBusy ? 'Lade Referenzpose …' : robotMode === 'gazebo' && datasetKey === 'ros-pai-cube' ? 'Arm und Würfel zurücksetzen' : 'Referenzpose laden'}</button>
              {!robotConnected && <small>Zum Laden der Referenzpose zuerst den Roboter verbinden.</small>}
              {robotMode === 'gazebo' && datasetKey === 'ros-pai-cube' && <button className="ghost" onClick={() => void randomizeCube()} disabled={!robotConnected || reference?.datasetKey !== 'ros-pai-cube' || robotBusy}>{cubeBusy ? 'Versetze Würfel …' : 'Würfel zufällig versetzen'}</button>}
              <button onClick={() => void searchPose()} disabled={!robotConnected || !cameraActive || sourceMode !== 'camera' || !reference?.object || robotBusy}>{searchBusy ? 'Suche läuft …' : 'Pose suchen'}</button>
              <button onClick={() => void executeAction()} disabled={robotBusy}>{executeBusy ? 'Aktion läuft …' : 'Aktion ausführen'}</button>
              <label className="switch-label collision-switch" title="Aus: Überschneidungen der URDF-Kollisionskörper werden nur protokolliert, nicht blockiert"><input type="checkbox" checked={checkCollisions} onChange={e => setCheckCollisions(e.target.checked)} disabled={robotBusy} /><span className="switch" />Kollisionsprüfung</label>
              {!checkCollisions && <p className="action-state collision-warning">Kollisionsprüfung aus: Selbstkollisionen blockieren die Aktion nicht. Arm beobachten und bei Bedarf „Stoppen“.</p>}
              {reference?.object && selectedDemoStart === null && <small>Externe Referenz: Posensuche möglich; Aktion nur mit Demonstrationsdaten.</small>}
              {robotBusy && <button className="ghost" onClick={() => void stopRobotTask()}>Stoppen</button>}
              {yoloeWarning && (yoloeWarning.yoloeMissStreakMax ?? 0) >= (yoloeWarning.yoloeMissWarningFrames ?? 6) && <p className="action-state prompt-warning">⚠ YOLOE hat das Objekt {searchBusy && (yoloeWarning.yoloeMissStreak ?? 0) >= (yoloeWarning.yoloeMissWarningFrames ?? 6) ? `gerade in ${yoloeWarning.yoloeMissStreak}` : `bis zu ${yoloeWarning.yoloeMissStreakMax}`} Bildern in Folge nicht gefunden{yoloeWarning.yoloeConfidence != null ? ` (letzte Konfidenz ${yoloeWarning.yoloeConfidence.toFixed(2)})` : ''}. Prompt „{activePrompt}“ prüfen, z. B. genauer beschreiben, und den Referenzframe danach neu wählen.</p>}
              {searchResult && <p className="action-state">{searchResult.matched ? `Pose gefunden · IoU ${searchResult.bestMetrics?.iou?.toFixed(2) ?? '—'} · LPIPS ${searchResult.bestMetrics?.lpips?.toFixed(3) ?? '—'}` : `Kein Treffer nach ${searchResult.trials} Versuchen · bester Suchwert ${searchResult.bestDistance?.toFixed(4) ?? '—'}${searchResult.stopReason ? ` · ${searchResult.stopReason}` : ''}`}</p>}
              {searchResult?.trialDetails?.some(trial => trial.rollDeg !== null) && <small>Roll-Proben: {searchResult.trialDetails.filter(trial => trial.rollDeg !== null).map(trial => `${trial.rollDeg!.toFixed(1)}°`).join(', ')}</small>}
              {actionMessage && <p className="action-state">{actionMessage}</p>}
              {robotConnected && <a href="/api/robot/diagnostics" download className="diagnostics-link">Bewegungsprotokoll herunterladen</a>}
            </aside>
          </div>
          <Metrics data={live} />
          {(live?.source || segmentationLabel) && <p className="footnote">{live?.source ? `Maske: ${live.source}` : ''}{live?.source && segmentationLabel ? ' · ' : ''}{segmentationLabel ? `Segmentierung: ${segmentationLabel}` : ''}</p>}
          {sourceMode === 'camera' && live?.normalized && <div className="normalized"><img src={live.normalized} alt="Normiertes Liveobjekt" /><span>Objekt auf weißem Hintergrund<br /><small>normiert für den Perspektivvergleich</small></span></div>}
          {liveError && <p className="error">{liveError}</p>}
        </section>
      </div>

      <p className="footnote">LPIPS vergleicht die normierten Objektbilder. Die Suche berücksichtigt zusätzlich die unnormierte Objektgröße. Für die Robotersteuerung wird die Kamera benötigt.</p>
    </main>
  </div>
}
