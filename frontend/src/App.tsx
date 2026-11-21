import { useEffect, useRef, useState } from 'react'

type ObjectInfo = {
  x: number; y: number; width: number; height: number
  areaPx: number; areaPercent: number; centerX: number; centerY: number
  confidence: number | null
}
type Analysis = {
  image: string; maskOverlay: string | null; normalized: string | null; width: number; height: number
  object: ObjectInfo | null; prompt: string; source?: string | null
  comparison?: { scaleRatio: number; depthDirection: string; lpips: number | null; distance: number | null } | null
}
type DemoInfo = { name: string; fps: number; durationS: number; episodeIndex: number; totalEpisodes: number; videoStartS: number }
type SearchResult = { matched: boolean; bestDistance: number; bestPositionM: number[]; trials: number; matchReady: boolean }

async function readJson(response: Response) {
  const body = await response.json()
  if (!response.ok) throw new Error(body.detail || 'Anfrage fehlgeschlagen')
  return body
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

export default function App() {
  const [reference, setReference] = useState<Analysis | null>(null)
  const [live, setLive] = useState<Analysis | null>(null)
  const [refSeg, setRefSeg] = useState(true)
  const [liveSeg, setLiveSeg] = useState(true)
  const [sam2Enabled, setSam2Enabled] = useState(true)
  const [prompt, setPrompt] = useState('spray bottle')
  const [activePrompt, setActivePrompt] = useState('spray bottle')
  const [images, setImages] = useState<File[]>([])
  const [selectedImage, setSelectedImage] = useState(0)
  const [videoUrl, setVideoUrl] = useState<string | null>(null)
  const [videoName, setVideoName] = useState('')
  const [videoUrlInput, setVideoUrlInput] = useState('')
  const [urlBusy, setUrlBusy] = useState(false)
  const [showReferencePreview, setShowReferencePreview] = useState(true)
  const [demoInfo, setDemoInfo] = useState<DemoInfo | null>(null)
  const [episodeIndex, setEpisodeIndex] = useState(0)
  const [isDemoVideo, setIsDemoVideo] = useState(false)
  const [referenceTime, setReferenceTime] = useState(8.67)
  const [selectedDemoStart, setSelectedDemoStart] = useState<number | null>(null)
  const [selectedDemoEpisodeIndex, setSelectedDemoEpisodeIndex] = useState<number | null>(null)
  const [actionCount, setActionCount] = useState<number | null>(null)
  const [demoEnd, setDemoEnd] = useState(35)
  const [robotPort, setRobotPort] = useState('')
  const [datasetKey, setDatasetKey] = useState('tele-test')
  const [robotMode, setRobotMode] = useState<'hardware' | 'gazebo'>('hardware')
  const [gazeboUrl, setGazeboUrl] = useState('http://127.0.0.1:8765')
  const [robotConnected, setRobotConnected] = useState(false)
  const [threshold, setThreshold] = useState(0.12)
  const [searchBusy, setSearchBusy] = useState(false)
  const [executeBusy, setExecuteBusy] = useState(false)
  const [initialPoseBusy, setInitialPoseBusy] = useState(false)
  const [matchReady, setMatchReady] = useState(false)
  const [searchResult, setSearchResult] = useState<SearchResult | null>(null)
  const [actionMessage, setActionMessage] = useState('')
  const [robotError, setRobotError] = useState('')
  const [cameraIndex, setCameraIndex] = useState(0)
  const [cameraActive, setCameraActive] = useState(false)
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
  const robotBusy = searchBusy || executeBusy || initialPoseBusy

  useEffect(() => {
    fetch('/api/status').then(readJson).then(status => { setCameraIndex(status.cameraIndex); setRobotConnected(status.robotConnected); setMatchReady(status.matchReady); setRobotMode(status.robotMode); setDatasetKey(status.datasetKey); setRobotPort(status.defaultFollowerPort); if (status.robotConnected && status.robotMode === 'gazebo') setCameraActive(true) }).catch(() => {})
    fetch('/api/demo/info?episode_index=0').then(readJson).then((info: DemoInfo) => setDemoInfo(info)).catch(() => {})
  }, [])

  useEffect(() => () => { if (videoUrl?.startsWith('blob:')) URL.revokeObjectURL(videoUrl) }, [videoUrl])
  useEffect(() => () => { if (liveVideoUrl) URL.revokeObjectURL(liveVideoUrl) }, [liveVideoUrl])

  useEffect(() => {
    if (selectedDemoStart === null || selectedDemoEpisodeIndex === null || demoEnd <= selectedDemoStart) { setActionCount(null); return }
    let cancelled = false
    const timer = window.setTimeout(() => {
      const query = new URLSearchParams({ start_s: String(selectedDemoStart), end_s: String(demoEnd), episode_index: String(selectedDemoEpisodeIndex) })
      fetch(`/api/demo/actions?${query}`).then(readJson).then(data => { if (!cancelled) setActionCount(data.count) })
        .catch(() => { if (!cancelled) setActionCount(null) })
    }, 250)
    return () => { cancelled = true; window.clearTimeout(timer) }
  }, [selectedDemoStart, selectedDemoEpisodeIndex, demoEnd])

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

  const chooseImages = (files: FileList | null) => {
    if (!files?.length) return
    const selected = Array.from(files).filter(file => file.type.startsWith('image/'))
    if (!selected.length) return
    setVideoUrl(null); setVideoName('')
    setShowReferencePreview(true)
    setIsDemoVideo(false); setSelectedDemoStart(null); setSelectedDemoEpisodeIndex(null); setMatchReady(false); referenceDemoStart.current = null; referenceEpisodeIndex.current = null
    setImages(selected); setSelectedImage(0)
    void submitReference(selected[0], refSeg, activePrompt, null, null)
  }

  const activateExternalVideo = (url: string, name: string) => {
    setImages([])
    setReference(null); setShowReferencePreview(false)
    referenceBlob.current = null
    setIsDemoVideo(false); setSelectedDemoStart(null); setSelectedDemoEpisodeIndex(null); setMatchReady(false); referenceDemoStart.current = null; referenceEpisodeIndex.current = null
    setSearchResult(null); setActionMessage('')
    setVideoUrl(url)
    setVideoName(name)
  }

  const chooseVideo = (file: File | undefined) => {
    if (file) activateExternalVideo(URL.createObjectURL(file), file.name)
  }

  const openVideoUrl = async () => {
    const url = videoUrlInput.trim()
    if (!url) { setError('Bitte eine Video-URL eingeben'); return }
    setError(''); setUrlBusy(true)
    try {
      const response = await fetch('/api/video-url', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url }),
      })
      const loaded = await readJson(response) as { videoUrl: string; name: string }
      activateExternalVideo(loaded.videoUrl, loaded.name)
    } catch (e) { setError((e as Error).message) }
    finally { setUrlBusy(false) }
  }

  const loadDatasetEpisode = async (index: number, showVideo: boolean) => {
    const requestId = ++episodeRequestId.current
    setEpisodeIndex(index); setError('')
    if (showVideo) {
      setSelectedDemoStart(null); setSelectedDemoEpisodeIndex(null); setMatchReady(false)
      setReference(null); referenceDemoStart.current = null; referenceEpisodeIndex.current = null
    }
    try {
      const info = await readJson(await fetch(`/api/demo/info?episode_index=${index}`)) as DemoInfo
      if (requestId !== episodeRequestId.current) return
      setDemoInfo(info)
      if (!showVideo) return
      setImages([])
      referenceDemoStart.current = null; referenceEpisodeIndex.current = null; referenceBlob.current = null
      setShowReferencePreview(false)
      setIsDemoVideo(true)
      setReferenceTime(index === 0 ? Math.min(8.67, info.durationS) : 0)
      setVideoUrl(`/api/demo/video?episode_index=${index}`)
      setVideoName(`${info.name} · Episode ${index}`)
      setDemoEnd(Math.min(35, info.durationS))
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

  const connectRobot = async () => {
    setRobotError('')
    try {
      await readJson(await fetch('/api/robot/connect', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ port: robotPort, mode: robotMode, gazebo_url: gazeboUrl }) }))
      setRobotConnected(true)
      setMatchReady(false)
      if (robotMode === 'gazebo') { setSourceMode('camera'); setCameraActive(true); setLive(null) }
    } catch (e) { setRobotError((e as Error).message) }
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
    setRobotError(''); setSearchResult(null); setMatchReady(false); setActionMessage(''); setSearchBusy(true)
    try {
      const result = await readJson(await fetch('/api/robot/search', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ threshold }),
      })) as SearchResult
      setSearchResult(result)
      setMatchReady(result.matchReady)
    } catch (e) { setRobotError((e as Error).message) }
    finally { setSearchBusy(false) }
  }

  const setSimInitialPose = async () => {
    setRobotError(''); setInitialPoseBusy(true); setMatchReady(false)
    try {
      await readJson(await fetch('/api/robot/sim/initial-pose', { method: 'POST' }))
      setActionMessage('Gazebo-Startpose aus der Demonstration geladen')
    } catch (e) { setRobotError((e as Error).message) }
    finally { setInitialPoseBusy(false) }
  }

  const executeAction = async () => {
    setRobotError(''); setActionMessage(''); setExecuteBusy(true)
    try {
      const result = await readJson(await fetch('/api/robot/execute', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ end_s: demoEnd }),
      })) as { actionsSent: number }
      setMatchReady(false)
      setActionMessage(`${result.actionsSent} Gelenkaktionen ausgeführt`)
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
          <small>{robotConnected ? robotMode === 'gazebo' ? 'Gazebo verbunden' : 'Follower verbunden' : 'Nicht verbunden'}</small>
        </div>
        <div className="settings-row">
          <label htmlFor="search-threshold">Ähnlichkeitsabstand ≤</label>
          <input id="search-threshold" className="number-input" type="number" min="0.001" max="10" step="0.01" value={threshold} onChange={e => setThreshold(Number(e.target.value))} disabled={robotBusy} />
          <label htmlFor="demo-end">Bewegung bis (s)</label>
          <input id="demo-end" className="number-input" type="number" min={selectedDemoStart ?? 0} max={demoInfo?.durationS} step="0.1" value={demoEnd} onChange={e => setDemoEnd(Number(e.target.value))} disabled={robotBusy} />
          <small>{selectedDemoStart === null ? 'LeRobot-Frame als Referenz wählen' : `Episode ${selectedDemoEpisodeIndex ?? 0} · Start ${selectedDemoStart.toFixed(2)} s${actionCount === null ? '' : ` · ${actionCount} Aktionen`}`}</small>
        </div>
        {robotError && <p className="error">{robotError}</p>}
      </section>

      <div className="workspace">
        <section className="panel">
          <div className="panel-heading"><div><span className="step">01</span><h2>Trainingsframe</h2></div><label className="switch-label"><input type="checkbox" checked={refSeg} onChange={e => changeRefSeg(e.target.checked)} /><span className="switch" />Segmentierung</label></div>
          <div className="toolbar">
            <label className="file-button">Bilder auswählen<input type="file" accept="image/*" multiple onChange={e => chooseImages(e.target.files)} /></label>
            <label className="file-button secondary">Video auswählen<input type="file" accept="video/*" onChange={e => chooseVideo(e.target.files?.[0])} /></label>
            {demoInfo && <><label className="episode-select">Episode <select aria-label="Episodenindex" value={episodeIndex} onChange={e => void loadDatasetEpisode(Number(e.target.value), isDemoVideo)} disabled={robotBusy}>{Array.from({ length: demoInfo.totalEpisodes }, (_, index) => <option key={index} value={index}>{index}</option>)}</select></label><button className="ghost" onClick={() => void loadDatasetEpisode(episodeIndex, true)} disabled={robotBusy || demoInfo.episodeIndex !== episodeIndex}>LeRobot-Video laden</button></>}
          </div>
          <div className="video-url-row"><label htmlFor="training-video-url">Video-URL</label><input id="training-video-url" type="url" value={videoUrlInput} onChange={e => setVideoUrlInput(e.target.value)} onKeyDown={e => { if (e.key === 'Enter') void openVideoUrl() }} placeholder="https://…/video.mp4" disabled={urlBusy} /><button onClick={() => void openVideoUrl()} disabled={urlBusy}>{urlBusy ? 'Lade Video …' : 'URL öffnen'}</button></div>
          {images.length > 0 && <div className="source-row"><span>{images.length} Trainingsbilder</span><select value={selectedImage} onChange={e => { const i = Number(e.target.value); setSelectedImage(i); void submitReference(images[i], refSeg) }}>{images.map((file, i) => <option key={`${file.name}-${i}`} value={i}>{i + 1}. {file.name}</option>)}</select></div>}
          <div className="toolbar source-tabs training-tabs"><button className={videoUrl && !showReferencePreview ? '' : 'ghost'} onClick={() => setShowReferencePreview(false)} disabled={!videoUrl}>Video</button><button className={showReferencePreview ? '' : 'ghost'} onClick={() => setShowReferencePreview(true)} disabled={!reference}>Referenzbild</button></div>
          {videoUrl && <div className="source-row"><span>{videoName}</span><button onClick={() => void captureVideoFrame()} disabled={busy || showReferencePreview}>Frame als Referenz übernehmen</button></div>}
          {videoUrl && isDemoVideo && !showReferencePreview && <div className="demo-time"><label>Startzeit (s) <input type="number" min="0" max={demoInfo?.durationS} step={1 / (demoInfo?.fps || 30)} value={referenceTime} onChange={e => { const t = Number(e.target.value); setReferenceTime(t); if (videoRef.current && demoInfo && Number.isFinite(t)) videoRef.current.currentTime = demoInfo.videoStartS + t }} /></label><span>Episode {episodeIndex} · gewählter Frame ist Referenz und Start der Aktionen.</span></div>}
          <div className="frame training-screen">
            {videoUrl && <video ref={videoRef} src={videoUrl} controls playsInline preload="metadata" style={{ display: showReferencePreview ? 'none' : 'block' }} onLoadedMetadata={e => { if (isDemoVideo && demoInfo) e.currentTarget.currentTime = demoInfo.videoStartS + referenceTime }} onTimeUpdate={e => syncDemoVideoTime(e.currentTarget)} onSeeked={e => syncDemoVideoTime(e.currentTarget)} onError={() => setError('Das Videoformat konnte im Browser nicht abgespielt werden')} />}
            {showReferencePreview && (reference ? <img src={reference.image} alt="Ausgewählter Trainingsframe" /> : <div className="placeholder"><div className="placeholder-icon">▧</div><strong>Kein Referenzframe</strong><span>Wähle Bilder oder ein Video aus.</span></div>)}
            {busy && <div className="loading">Analysiere Referenzbild …</div>}
          </div>
          <Metrics data={reference} />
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
          <div className="toolbar"><label className="switch-label"><input type="checkbox" checked={sam2Enabled} onChange={e => { setSam2Enabled(e.target.checked); setLive(null); if (sourceMode === 'video') resetVideoTracking(); else void fetch('/api/tracking/reset', { method: 'POST' }) }} /><span className="switch" />SAM 2.1 Tiny · 1 Frame/s</label></div>
          <div className="live-stage">
            <div className="live-media">
              <div className="frame">{sourceMode === 'video' ? liveVideoUrl ? <div className="video-frame"><video ref={liveVideoRef} src={liveVideoUrl} controls playsInline preload="metadata" onSeeking={() => { if (!programmaticSeekRef.current) resetVideoTracking() }} onPlay={() => resetVideoTracking()} /><img className="mask-overlay" src={live?.maskOverlay ?? ''} alt="" style={{ display: live?.maskOverlay ? 'block' : 'none' }} /></div> : <div className="placeholder"><div className="placeholder-icon">▧</div><strong>Kein Testvideo</strong><span>Video auswählen und zum Startzeitpunkt springen.</span></div> : live ? <img src={live.image} alt="Livebild der SO-101 Kamera" /> : <div className="placeholder"><div className="placeholder-icon">◉</div><strong>Kein Kamerabild</strong><span>Kameraindex wählen und verbinden.</span></div>}{videoBusy && <div className="loading">SAM 2 verarbeitet den Frame …</div>}</div>
              <div className="image-comparison">
                <div><span>LPIPS · Perspektive</span><strong>{comparison?.lpips == null ? '—' : comparison.lpips.toFixed(4)}</strong><small>kleiner = ähnlicher</small></div>
                <div><span>Größenähnlichkeit</span><strong>{sizeSimilarity == null ? '—' : `${sizeSimilarity.toFixed(1)} %`}</strong><small>{comparison ? `${comparison.scaleRatio.toFixed(3)}× · Kamera ${comparison.depthDirection}` : 'Live / Referenz'}</small></div>
                <div><span>Suchabstand</span><strong>{comparison?.distance == null ? '—' : comparison.distance.toFixed(4)}</strong><small>LPIPS + Größenfehler</small></div>
              </div>
            </div>
            <aside className="action-rail" aria-label="Roboteraktionen">
              {robotMode === 'gazebo' && <button className="ghost" onClick={() => void setSimInitialPose()} disabled={!robotConnected || selectedDemoStart === null || robotBusy}>{initialPoseBusy ? 'Lade Startpose …' : 'Startpose laden'}</button>}
              <button onClick={() => void searchPose()} disabled={!robotConnected || !cameraActive || sourceMode !== 'camera' || selectedDemoStart === null || robotBusy}>{searchBusy ? 'Suche läuft …' : 'Pose suchen'}</button>
              <button onClick={() => void executeAction()} disabled={!robotConnected || !matchReady || selectedDemoStart === null || demoEnd <= selectedDemoStart || robotBusy}>{executeBusy ? 'Aktion läuft …' : 'Aktion ausführen'}</button>
              {robotBusy && <button className="ghost" onClick={() => void stopRobotTask()}>Stoppen</button>}
              {searchResult && <p className="action-state">{searchResult.matched ? `Pose gefunden · Abstand ${searchResult.bestDistance.toFixed(4)}` : `Kein Treffer nach ${searchResult.trials} Versuchen · bester Abstand ${searchResult.bestDistance.toFixed(4)}`}</p>}
              {actionMessage && <p className="action-state">{actionMessage}</p>}
            </aside>
          </div>
          <Metrics data={live} />
          {live?.source && <p className="footnote">Maske: {live.source}</p>}
          {sourceMode === 'camera' && live?.normalized && <div className="normalized"><img src={live.normalized} alt="Normiertes Liveobjekt" /><span>Objekt auf weißem Hintergrund<br /><small>normiert für den Perspektivvergleich</small></span></div>}
          {liveError && <p className="error">{liveError}</p>}
        </section>
      </div>

      <p className="footnote">LPIPS vergleicht die normierten Objektbilder. Die Suche berücksichtigt zusätzlich die unnormierte Objektgröße. Für die Robotersteuerung wird die Kamera benötigt.</p>
    </main>
  </div>
}
