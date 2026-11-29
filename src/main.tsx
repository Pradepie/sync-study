import React, { useCallback, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  deleteJob,
  getHealth,
  getJob,
  upload,
  validateFile,
  validateVideoMetadata,
  type Analysis,
  type Health,
  type Job,
} from './api';
import { HeroNarrativeStage } from './HeroNarrativeStage';
import { ResultDetails } from './ResultDetails';
import './style.css';

type Phase = 'idle' | 'uploading' | Job['status'];

const Icon = ({
  name,
  size = 18,
}: {
  name: 'arrow' | 'upload' | 'play' | 'check' | 'close' | 'chevron';
  size?: number;
}) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 24 24"
    fill="none"
    stroke="currentColor"
    strokeWidth="1.75"
    strokeLinecap="round"
    strokeLinejoin="round"
    aria-hidden="true"
  >
    {name === 'arrow' ? (
      <path d="M5 12h14M13 6l6 6-6 6" />
    ) : name === 'upload' ? (
      <>
        <path d="M12 15V4" />
        <path d="m7 9 5-5 5 5" />
        <path d="M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3" />
      </>
    ) : name === 'play' ? (
      <path d="m9 6 10 6-10 6z" />
    ) : name === 'check' ? (
      <path d="m5 12 5 5L20 7" />
    ) : name === 'chevron' ? (
      <path d="m6 9 6 6 6-6" />
    ) : (
      <path d="M6 6l12 12M18 6 6 18" />
    )}
  </svg>
);

function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [serviceError, setServiceError] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState('');
  const [phase, setPhase] = useState<Phase>('idle');
  const [progress, setProgress] = useState<number | null>(null);
  const [jobId, setJobId] = useState('');
  const [result, setResult] = useState<Analysis | null>(null);
  const [error, setError] = useState('');
  const [dragging, setDragging] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [duration, setDuration] = useState<number | null>(null);
  const [mediaError, setMediaError] = useState('');
  const [recoveryId, setRecoveryId] = useState('');
  const [recovering, setRecovering] = useState(false);
  const picker = useRef<HTMLInputElement>(null);

  const processing = phase === 'uploading' || phase === 'queued' || phase === 'processing';
  const busy = processing || deleting;

  const refreshHealth = useCallback(async () => {
    try {
      setHealth(await getHealth());
      setServiceError(false);
    } catch {
      setHealth(null);
      setServiceError(true);
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
  }, [refreshHealth]);

  useEffect(() => {
    if (!file) {
      setPreview('');
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  useEffect(() => {
    if (!jobId || (phase !== 'queued' && phase !== 'processing')) return;
    const controller = new AbortController();
    let timeout: ReturnType<typeof setTimeout>;

    const poll = async () => {
      try {
        const job = await getJob(jobId, controller.signal);
        if (job.status === 'completed_research_only') {
          if (!job.result) throw new Error('The service returned an incomplete result.');
          setResult(job.result);
          setPhase(job.status);
        } else if (job.status === 'failed' || job.status === 'interrupted') {
          setError(job.error || 'Analysis did not complete.');
          setPhase(job.status);
        } else if (job.status === 'queued' || job.status === 'processing') {
          setPhase(job.status);
          timeout = setTimeout(poll, 500);
        } else {
          throw new Error('The service returned an unknown job state.');
        }
      } catch (e) {
        if (!controller.signal.aborted) {
          setError(e instanceof Error ? e.message : 'Unable to check the job.');
          setPhase('failed');
        }
      }
    };

    void poll();
    return () => {
      controller.abort();
      clearTimeout(timeout);
    };
  }, [jobId, phase]);

  function choose(candidate?: File) {
    if (!candidate || busy) return;
    if (jobId) {
      setError('Delete the current saved result before choosing another video.');
      return;
    }
    const problem = validateFile(candidate);
    setError(problem || '');
    if (!problem) {
      setDuration(null);
      setMediaError('');
      setFile(candidate);
      setPhase('idle');
      setResult(null);
      setJobId('');
    }
  }

  async function submit() {
    if (!file || busy || jobId || duration === null || !!mediaError) return;
    setError('');
    setResult(null);
    setPhase('uploading');
    setProgress(0);
    try {
      const id = await upload(file, setProgress);
      setJobId(id);
      setPhase('queued');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Upload failed.');
      setPhase('failed');
    }
  }

  async function recoverJob(existingId = recoveryId.trim()) {
    if (!/^[a-f0-9]{32}$/.test(existingId)) {
      setError('Enter the 32-character job ID shown when the analysis was submitted.');
      return;
    }
    setRecovering(true);
    setError('');
    try {
      const id = existingId;
      const job = await getJob(id);
      setJobId(id);
      setPhase(job.status);
      setResult(job.result ?? null);
      if (job.status === 'failed' || job.status === 'interrupted') {
        setError(job.error || 'Analysis did not complete.');
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not recover the job.');
    } finally {
      setRecovering(false);
    }
  }

  async function removeJob() {
    if (deleting) return;
    setDeleting(true);
    try {
      await deleteJob(jobId);
      setResult(null);
      setJobId('');
      setFile(null);
      setPhase('idle');
      setError('');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not delete the saved result.');
    } finally {
      setDeleting(false);
    }
  }

  const healthLabel = serviceError
    ? 'Service offline'
    : !health
      ? 'Checking service'
      : health.model === 'unavailable'
        ? 'Model unavailable'
        : 'Model configured · unverified';

  const statusTone = serviceError
    ? 'error'
    : !health || health.model === 'unavailable'
      ? 'warn'
      : 'good';

  return (
    <>
      <header className="header">
        <div className="header-inner">
          <a className="brand" href="#top" aria-label="Sync Study home">
            <span className="brand-mark" aria-hidden="true" />
            <span>
              SYNC<span className="brand-light"> / STUDY</span>
            </span>
          </a>
          <nav aria-label="Main navigation">
            <a href="#approach">The approach</a>
            <a href="#limitations">Research notes</a>
          </nav>
          <a className="header-link" href="#analysis">
            Open workspace <Icon name="arrow" size={15} />
          </a>
        </div>
      </header>

      <main id="top">
        <section className="hero">
          <div className="container hero-grid">
            <div className="hero-copy">
              <div className="eyebrow hero-enter hero-enter-1">
                <span>AUDIO-VISUAL RESEARCH</span>
                <span className="eyebrow-index">01</span>
              </div>

              <h1 className="hero-enter hero-enter-2">
                Beyond
                <br />
                <em>what you see.</em>
              </h1>

              <p className="hero-thesis hero-enter hero-enter-3">
                The face speaks. The voice responds. But do they agree?
              </p>

              <p className="hero-description hero-enter hero-enter-3">
                Investigating the relationship between voice, facial movement and time.
              </p>

              <div className="hero-actions hero-enter hero-enter-4">
                <a className="button dark" href="#analysis">
                  Explore the workspace <Icon name="arrow" size={16} />
                </a>
                <a className="text-link" href="#approach">
                  <span className="circle-icon">
                    <Icon name="play" size={11} />
                  </span>
                  How it works
                </a>
              </div>

              <div className="hero-bottom hero-enter hero-enter-5">
                <div className="signal-mark" aria-hidden="true">
                  <i />
                  <i />
                  <i />
                  <i />
                  <i />
                  <i />
                  <i />
                  <i />
                  <i />
                  <i />
                  <i />
                  <i />
                  <i />
                  <i />
                  <i />
                </div>
                <div>
                  <strong>Two signals. One research question.</strong>
                  <span>Conceptual illustration opposite · Measured analysis below</span>
                </div>
              </div>
            </div>

            <div className="hero-enter hero-enter-3">
              <HeroNarrativeStage />
            </div>
          </div>
        </section>

        <section className="workspace section" id="analysis">
          <div className="container">
            <div className="section-heading">
              <div>
                <div className="eyebrow muted">
                  <span>THE WORKSPACE</span>
                  <span className="eyebrow-index">02</span>
                </div>
                <h2>
                  Bring a video
                  <br />
                  <em>into focus.</em>
                </h2>
              </div>
              <p>
                Start with a consented talking-face video. Your file is processed by the configured local research
                service.
              </p>
            </div>

            <div className="input-mode">
              <div className="input-mode-title">
                <span className="micro">INPUT MODE</span>
                <strong>Single MP4</strong>
              </div>
              <p>The classifier uses the embedded audio and video from the same file.</p>
            </div>

            <div className="workspace-grid">
              <div className="upload-card">
                <div className="card-title">
                  <div>
                    <span className="micro">01 / YOUR VIDEO</span>
                    <h3>Video input</h3>
                  </div>
                  <span className={`mini-status status-${statusTone}`}>
                    <span className="status-glyph" aria-hidden="true">
                      {statusTone === 'good' ? '●' : statusTone === 'warn' ? '▲' : '×'}
                    </span>
                    {healthLabel}
                  </span>
                </div>

                {!file ? (
                  <div
                    className={`dropzone ${dragging ? 'dragging' : ''}`}
                    onDragOver={(e) => {
                      e.preventDefault();
                      setDragging(true);
                    }}
                    onDragLeave={() => setDragging(false)}
                    onDrop={(e) => {
                      e.preventDefault();
                      setDragging(false);
                      choose(e.dataTransfer.files[0]);
                    }}
                  >
                    <div className="upload-icon">
                      <Icon name="upload" size={20} />
                    </div>
                    <strong>Drop your video here</strong>
                    <p>or choose a file from your device</p>
                    <button type="button" className="button outline" onClick={() => picker.current?.click()}>
                      Choose a video <Icon name="arrow" size={15} />
                    </button>
                    <span className="file-note">MP4 · UP TO 100 MB · MAX 30 SEC</span>
                  </div>
                ) : (
                  <div className="preview-box">
                    <div className="preview-media">
                      {preview && (
                        <video
                          src={preview}
                          controls
                          playsInline
                          preload="metadata"
                          aria-label="Selected video preview with embedded audio"
                          onLoadedMetadata={(e) => {
                            const d = e.currentTarget.duration;
                            setDuration(Number.isFinite(d) && d > 0 ? d : null);
                            setMediaError(
                              validateVideoMetadata(d, e.currentTarget.videoWidth, e.currentTarget.videoHeight) || ''
                            );
                          }}
                          onError={() => {
                            setDuration(null);
                            setMediaError('The browser cannot preview this video. Choose a supported MP4.');
                          }}
                        />
                      )}
                    </div>
                    <div className="file-row">
                      <div>
                        <strong>{file.name}</strong>
                        <span className="mono">
                          {(file.size / 1_000_000).toFixed(1)} MB · MP4
                          {duration !== null ? ` · ${duration.toFixed(1)} seconds` : ' · checking duration'}
                        </span>
                      </div>
                      <button
                        type="button"
                        className="icon-button"
                        onClick={() => {
                          setFile(null);
                          setResult(null);
                          setPhase('idle');
                          setJobId('');
                        }}
                        disabled={busy || !!jobId}
                        aria-label="Remove selected video"
                      >
                        <Icon name="close" size={16} />
                      </button>
                    </div>
                  </div>
                )}

                {file && (
                  <p className="preview-hint">
                    Use the video controls to play the embedded audio. The service checks audio and video streams before
                    analysis.
                  </p>
                )}

                <input
                  ref={picker}
                  type="file"
                  accept="video/mp4,.mp4"
                  hidden
                  onChange={(e) => {
                    choose(e.target.files?.[0]);
                    e.target.value = '';
                  }}
                />

                <p className="private-note">
                  <span aria-hidden="true">✳</span> Uploads are deleted after processing. Results stay in private
                  service storage until deleted.
                </p>

                {mediaError && (
                  <div className="notice error" role="alert">
                    {mediaError}
                  </div>
                )}
                {error && (
                  <div className="notice error" role="alert">
                    {error}
                  </div>
                )}

                <button
                  type="button"
                  className="button dark full"
                  onClick={submit}
                  disabled={
                    !file ||
                    busy ||
                    !!jobId ||
                    duration === null ||
                    !!mediaError ||
                    !health ||
                    health.model === 'unavailable'
                  }
                >
                  <span>
                    {deleting
                      ? 'Deleting saved result…'
                      : jobId && !busy
                        ? 'Delete saved result to continue'
                        : phase === 'uploading'
                          ? `Uploading${progress !== null ? ` · ${progress}%` : '…'}`
                          : phase === 'queued'
                            ? 'Waiting in queue…'
                            : phase === 'processing'
                              ? 'Analysis in progress…'
                              : 'Start analysis'}
                  </span>
                  <Icon name="arrow" size={16} />
                </button>

                {processing && (
                  <div className="progress-block" aria-live="polite">
                    <span
                      className="progress-bar"
                      role="progressbar"
                      aria-label="Analysis progress"
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-valuenow={phase === 'uploading' && progress !== null ? progress : undefined}
                    >
                      <i
                        style={{ width: phase === 'uploading' && progress !== null ? `${progress}%` : '100%' }}
                        className={phase !== 'uploading' ? 'indeterminate' : ''}
                      />
                    </span>
                    <span>
                      {phase === 'uploading'
                        ? 'Sending video to the local service'
                        : phase === 'queued'
                          ? 'Waiting for an available analysis worker'
                          : 'Extracting features and analyzing video. Timing varies.'}
                    </span>
                  </div>
                )}

                {jobId && (
                  <p className="job-reference">
                    Job ID: <code>{jobId}</code>
                    <br />
                    Save this ID to recover the job after a refresh.{' '}
                    {phase === 'failed' && (
                      <button type="button" onClick={() => recoverJob(jobId)} disabled={recovering}>
                        Check job status
                      </button>
                    )}
                  </p>
                )}

                {!jobId && (
                  <details className="recovery">
                    <summary>
                      <span>Recover a saved job</span>
                      <span className="chevron">
                        <Icon name="chevron" size={15} />
                      </span>
                    </summary>
                    <p>Enter the job ID. Results remain private on this service until deleted.</p>
                    <label htmlFor="recover-id">Job ID</label>
                    <div className="recovery-controls">
                      <input
                        id="recover-id"
                        className="token"
                        value={recoveryId}
                        onChange={(e) => setRecoveryId(e.target.value)}
                        placeholder="32-character hexadecimal job ID"
                        autoComplete="off"
                      />
                      <button
                        type="button"
                        className="button outline"
                        onClick={() => recoverJob()}
                        disabled={busy || recovering}
                      >
                        {recovering ? 'Checking…' : 'Recover job'}
                      </button>
                    </div>
                  </details>
                )}

                <div className="card-foot">
                  <span>
                    {serviceError
                      ? 'The local service could not be reached.'
                      : health?.model === 'unavailable'
                        ? 'A trained model is not currently available. Analysis cannot start.'
                        : 'Service configuration is not proof of model readiness or evaluation.'}
                  </span>{' '}
                  <button type="button" onClick={refreshHealth}>
                    Refresh status
                  </button>
                </div>
              </div>

              <div className="result-card" aria-live="polite">
                <div className="card-title">
                  <div>
                    <span className="micro">02 / RESEARCH OUTPUT</span>
                    <h3>Analysis</h3>
                  </div>
                  <span className="outline-tag">RESEARCH ONLY</span>
                </div>

                {result ? (
                  <ResultDetails result={result} />
                ) : (
                  <div className="empty-result">
                    <div className="empty-graphic" aria-hidden="true">
                      <span />
                      <span />
                      <span />
                      <i />
                    </div>
                    <h4>Clarity starts with context.</h4>
                    <p>Once a real analysis is complete, its assessment and experimental timing path will appear here.</p>
                    <div className="empty-tags">
                      <span>MODEL ASSESSMENT</span>
                      <span aria-hidden="true">·</span>
                      <span>ALIGNMENT PATH</span>
                    </div>
                  </div>
                )}

                <div className="result-footer">
                  <div className="result-footer-note">
                    <span aria-hidden="true">◌</span> Results are research observations, not identity verification.
                  </div>
                  {jobId && !processing && (
                    <button type="button" className="delete-result" onClick={removeJob} disabled={deleting}>
                      {deleting ? 'Deleting…' : 'Delete saved result'}
                    </button>
                  )}
                </div>
              </div>
            </div>
          </div>
        </section>

        <section className="approach section" id="approach">
          <div className="container">
            <div className="approach-top">
              <div>
                <div className="eyebrow muted">
                  <span>THE APPROACH</span>
                  <span className="eyebrow-index">03</span>
                </div>
                <h2>
                  Two perspectives.
                  <br />
                  <em>One timeline.</em>
                </h2>
              </div>
              <p>
                We explore the relationship between what a video shows and what its audio carries. Each step has a
                distinct role—and a clear limit.
              </p>
            </div>

            <div className="approach-grid">
              <article>
                <span className="step">01 / INPUT</span>
                <div className="step-icon" aria-hidden="true">
                  <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M2 12h3l2.5-6 4 12 3.5-9 2 3H22" />
                  </svg>
                </div>
                <h3>Listen to speech</h3>
                <p>Audio is prepared and encoded into time-indexed representations of the speech signal.</p>
              </article>

              <article>
                <span className="step">02 / VISUAL</span>
                <div className="step-icon" aria-hidden="true">
                  <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6S2 12 2 12Z" />
                    <circle cx="12" cy="12" r="2.75" />
                  </svg>
                </div>
                <h3>Observe the mouth</h3>
                <p>Facial landmarks identify the mouth region and extract visual features across the clip.</p>
              </article>

              <article>
                <span className="step">03 / RESEARCH</span>
                <div className="step-icon" aria-hidden="true">
                  <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M4 16c4 0 4-8 8-8s4 8 8 8" />
                    <path d="M4 8h16" strokeDasharray="2 2.5" opacity="0.55" />
                    <circle cx="8" cy="12" r="1.5" fill="currentColor" />
                    <circle cx="16" cy="12" r="1.5" fill="currentColor" />
                  </svg>
                </div>
                <h3>Study the timing</h3>
                <p>An experimental DTW path explores timing signals. Its usefulness is still being evaluated.</p>
              </article>
            </div>
          </div>
        </section>

        <section className="limitations section" id="limitations">
          <div className="container limitations-grid">
            <div className="limitation-mark" aria-hidden="true">
              ✳
            </div>
            <div>
              <div className="eyebrow">
                <span>A NOTE ON INTERPRETATION</span>
                <span className="eyebrow-index">04</span>
              </div>
              <h2>
                Built for inquiry,
                <br />
                <em>not certainty.</em>
              </h2>
            </div>
            <div className="limitation-copy">
              <p>
                Deepfake detection is an active area of research. Model outputs can be wrong, may not generalize, and do
                not establish a person’s identity or the authenticity of a video.
              </p>
              <a className="light-link" href="#analysis">
                Return to workspace <Icon name="arrow" size={16} />
              </a>
            </div>
          </div>
        </section>
      </main>

      <footer className="footer">
        <div className="container footer-inner">
          <a className="brand" href="#top">
            <span className="brand-mark" aria-hidden="true" />
            <span>
              SYNC<span className="brand-light"> / STUDY</span>
            </span>
          </a>
          <span className="footer-caption">AUDIO-VISUAL DEEPFAKE RESEARCH</span>
          <a className="footer-top" href="#top">
            Back to top ↑
          </a>
        </div>
      </footer>
    </>
  );
}

createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
