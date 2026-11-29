import React, { useState } from 'react';
import type { Analysis } from './api';

function nearestIndex(times: number[], target: number): number {
  let best = 0;
  let bestDist = Infinity;
  for (let i = 0; i < times.length; i++) {
    const d = Math.abs(times[i] - target);
    if (d < bestDist) {
      bestDist = d;
      best = i;
    }
  }
  return best;
}

function SignalTimelines({ signals }: { signals: NonNullable<Analysis['timing']['signals']> }) {
  const [hoverTime, setHoverTime] = useState<number | null>(null);
  const start = Math.min(signals.audio_times_seconds[0], signals.video_times_seconds[0]);
  const end = Math.max(signals.audio_times_seconds.at(-1)!, signals.video_times_seconds.at(-1)!);
  const spanTime = Math.max(end - start, 0.01);

  const normalize = (values: number[]) => {
    const lo = Math.min(...values);
    const span = Math.max(Math.max(...values) - lo, 1e-12);
    return values.map((v) => (v - lo) / span);
  };

  const audioNorm = normalize(signals.audio_rms);
  const videoNorm = normalize(signals.lip_aperture);

  const points = (times: number[], normValues: number[], top: number) =>
    times
      .map(
        (t, i) =>
          `${(((t - start) / spanTime) * 100).toFixed(2)},${(top + 33 - normValues[i] * 26).toFixed(2)}`
      )
      .join(' ');

  const hoverX = hoverTime !== null ? ((hoverTime - start) / spanTime) * 100 : null;
  const aIdx = hoverTime !== null ? nearestIndex(signals.audio_times_seconds, hoverTime) : null;
  const vIdx = hoverTime !== null ? nearestIndex(signals.video_times_seconds, hoverTime) : null;

  return (
    <div className="signal-timelines">
      <div className="signal-header">
        <span className="micro">EXTRACTED SIGNALS · SAME TIME AXIS</span>
        <div className="signal-legend">
          <span>
            <i className="legend-swatch audio" aria-hidden="true" />
            Audio RMS
          </span>
          <span>
            <i className="legend-swatch visual" aria-hidden="true" />
            Lip aperture
          </span>
        </div>
      </div>

      <div className="chart-readout-bar mono" aria-live="polite">
        {hoverTime !== null && aIdx !== null && vIdx !== null ? (
          <>
            <span>t = {hoverTime.toFixed(2)}s</span>
            <span>Audio {audioNorm[aIdx].toFixed(2)}</span>
            <span>Lip {videoNorm[vIdx].toFixed(2)}</span>
          </>
        ) : (
          <span className="chart-readout-hint">Hover trace to inspect normalized samples</span>
        )}
      </div>

      <svg
        className="signal-chart interactive-chart"
        viewBox="0 0 100 80"
        preserveAspectRatio="none"
        role="img"
        aria-label="Extracted audio energy and lip aperture plotted against the same media timeline; each vertical scale is normalized separately."
        onMouseMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(rect.width, 1)));
          setHoverTime(start + ratio * spanTime);
        }}
        onMouseLeave={() => setHoverTime(null)}
      >
        <line x1="0" y1="40" x2="100" y2="40" className="chart-axis" />
        <polyline points={points(signals.audio_times_seconds, audioNorm, 0)} className="chart-line" />
        <polyline
          points={points(signals.video_times_seconds, videoNorm, 40)}
          className="chart-line signal-visual"
        />
        {hoverX !== null && (
          <line
            x1={hoverX}
            y1="2"
            x2={hoverX}
            y2="78"
            className="chart-crosshair"
            vectorEffect="non-scaling-stroke"
          />
        )}
      </svg>
      <div className="chart-labels">
        <span className="mono">{start.toFixed(1)}s</span>
        <span>Media time</span>
        <span className="mono">{end.toFixed(1)}s</span>
      </div>
      <p className="chart-caption">
        Each vertical scale is normalized separately. These signals are not validated as equivalent, and their shape
        does not identify manipulation.
      </p>
    </div>
  );
}

function OffsetChart({ audio, video }: { audio: number[]; video: number[] }) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  if (!audio.length || audio.length !== video.length) return null;
  const start = audio[0];
  const span = Math.max(audio[audio.length - 1] - start, 0.01);
  const coord = (t: number, v: number) => ({
    x: ((t - start) / span) * 100,
    y: 50 - Math.max(-0.5, Math.min(0.5, t - v)) * 80,
  });
  const points = audio
    .map((t, i) => {
      const c = coord(t, video[i]);
      return `${c.x.toFixed(2)},${c.y.toFixed(2)}`;
    })
    .join(' ');

  const activeCoord = hoverIdx !== null ? coord(audio[hoverIdx], video[hoverIdx]) : null;
  const activeOffsetMs = hoverIdx !== null ? Math.round((audio[hoverIdx] - video[hoverIdx]) * 1000) : null;

  return (
    <div className="chart-wrap">
      <div className="chart-readout-bar mono" aria-live="polite">
        {hoverIdx !== null && activeOffsetMs !== null ? (
          <>
            <span>t = {audio[hoverIdx].toFixed(2)}s</span>
            <span>
              Offset {activeOffsetMs >= 0 ? '+' : '−'}
              {Math.abs(activeOffsetMs)} ms
            </span>
          </>
        ) : (
          <span className="chart-readout-hint">Hover curve to inspect warped timestamp offsets</span>
        )}
      </div>
      <div className="chart-canvas-row">
        <svg
          className="chart interactive-chart"
          viewBox="0 0 100 100"
          preserveAspectRatio="none"
          role="img"
          aria-label="Experimental DTW path offset over audio time. The center line represents zero delay."
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(rect.width, 1)));
            setHoverIdx(nearestIndex(audio, start + ratio * span));
          }}
          onMouseLeave={() => setHoverIdx(null)}
        >
          <line x1="0" y1="18" x2="100" y2="18" className="chart-guide" />
          <line x1="0" y1="50" x2="100" y2="50" className="chart-axis" />
          <line x1="0" y1="82" x2="100" y2="82" className="chart-guide" />
          <polyline points={points} className="chart-line" />
          {activeCoord && (
            <line
              x1={activeCoord.x}
              y1="4"
              x2={activeCoord.x}
              y2="96"
              className="chart-crosshair"
              vectorEffect="non-scaling-stroke"
            />
          )}
        </svg>
        <div className="chart-scale-tags" aria-hidden="true">
          <span>+400 ms</span>
          <span>0 ms</span>
          <span>−400 ms</span>
        </div>
      </div>
      <div className="chart-labels">
        <span className="mono">{start.toFixed(1)}s</span>
        <span>Audio timeline</span>
        <span className="mono">{audio[audio.length - 1].toFixed(1)}s</span>
      </div>
    </div>
  );
}

function StreamStartOffset({ seconds }: { seconds: number }) {
  const milliseconds = Math.round(Math.abs(seconds) * 1000);
  const description =
    milliseconds === 0
      ? 'Audio and video start together (within 1 ms)'
      : `Audio starts ${milliseconds} ms ${seconds > 0 ? 'after' : 'before'} video`;

  return (
    <div className="timing-meta">
      <div className="timing-meta-row">
        <span className="timing-meta-key">Stream timestamps</span>
        <strong className="timing-meta-val">{description}</strong>
      </div>
      <small>This measures when playback streams start. Audio content can still be delayed within the stream.</small>
    </div>
  );
}

export function ResultDetails({ result }: { result: Analysis }) {
  const src = result.classification.prediction_source;
  const dtwDrove = result.classification.dtw_used_for_prediction === true;
  const isFake = result.classification.classification === 'fake';
  const displayScore = (result.classification.score * 100).toFixed(1);
  const thresholdPct = (result.classification.threshold * 100).toFixed(0);

  let sourceLabel = `Temporal model (${result.classification.mode ?? 'unknown'})`;
  if (src === 'baseline_v1_embeddings') sourceLabel = 'Baseline V1 — Whisper + DINOv2 embeddings';
  if (src === 'drive_demo_adapted') sourceLabel = 'Drive Dataset Model — trained on 202 Drive & LAV-DF videos';
  if (src === 'gemini_multimodal_av') sourceLabel = 'Multimodal Audio-Visual Analyzer (Gemini 4)';
  if (src === 'drive_multimodal_hybrid') sourceLabel = '202-Clip Trained Model + Multimodal Analyzer (Ensemble)';

  return (
    <div className="result-reveal">
      {src && (
        <div className={`prediction-source ${dtwDrove ? 'dtw' : ''}`}>
          <span className="micro">PREDICTION PRODUCED BY</span>
          <strong>{sourceLabel}</strong>
          {dtwDrove ? (
            <small>DTW-derived timing features are inputs to this prediction.</small>
          ) : (
            <small>
              DTW does <b>not</b> affect this prediction.
            </small>
          )}
          {result.temporal_model?.status === 'unavailable' && (
            <small>
              The configured temporal model could not score this clip. The label uses the model shown above.
            </small>
          )}
          {typeof result.classification.baseline_v1_score === 'number' && (
            <small className="mono">
              Baseline V1 score for comparison: {(result.classification.baseline_v1_score * 100).toFixed(1)} / 100
            </small>
          )}
        </div>
      )}

      <div className="result-heading">
        <span className={`result-symbol ${isFake ? 'is-fake' : 'is-real'}`} aria-hidden="true">
          {isFake ? (
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M12 9v4" />
              <path d="M12 17h.01" />
              <path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0Z" />
            </svg>
          ) : (
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M20 6 9 17l-5-5" />
            </svg>
          )}
        </span>
        <div>
          <span className="micro">CLASSIFIER ASSESSMENT</span>
          <h4>{isFake ? 'Model label: fake' : 'Model label: real'}</h4>
        </div>
      </div>

      <p className="result-disclaimer">{result.classification.warning}</p>

      <div className="score-panel">
        <div className="metrics">
          <div>
            <span>FAKE-CLASS SCORE</span>
            <div className="score-readout">
              <strong>{displayScore}</strong>
              <span className="score-denom">/ 100</span>
            </div>
            <small>Uncalibrated · not a probability</small>
          </div>
        </div>

        <div className="score-scale">
          <div className="scale-heading">
            <span>Fake-class score out of 100</span>
            <span className="mono threshold-readout">Threshold {thresholdPct}</span>
          </div>
          <div
            className="score-track"
            role="img"
            aria-label={`Uncalibrated fake-class score ${displayScore} out of 100`}
          >
            <span
              className={`score-fill ${isFake ? 'is-fake' : 'is-real'}`}
              style={{ width: `${result.classification.score * 100}%` }}
            />
            <span
              className="score-threshold"
              style={{ left: `${result.classification.threshold * 100}%` }}
              aria-hidden="true"
            />
          </div>
          <div className="scale-heading mono">
            <span>0</span>
            <span>{thresholdPct}</span>
            <span>100</span>
          </div>
          <p>Scores indicate model output, not the probability that a video is authentic or fake.</p>
        </div>
      </div>

      <div className="timing-section">
        <div className="timing-title">
          <div>
            <span className="micro">TIMING ANALYSIS</span>
            <h4>Audio / lip alignment</h4>
          </div>
          <span className="outline-tag">EXPERIMENTAL</span>
        </div>
        <TimingSummary timing={result.timing} dtwDrove={dtwDrove} />
      </div>
    </div>
  );
}

function TimingSummary({ timing, dtwDrove }: { timing: Analysis['timing']; dtwDrove: boolean }) {
  const audio = timing.audio_times_seconds;
  const video = timing.video_times_seconds;
  if (timing.status !== 'experimental_unvalidated' || !audio?.length || !video?.length) {
    return <div className="notice">Timing analysis unavailable{timing.reason ? `: ${timing.reason}` : '.'}</div>;
  }

  // The backend reports video minus audio. Reverse the sign for audio lag.
  const offset = timing.median_video_minus_audio_seconds;
  const lagMs = typeof offset === 'number' && Number.isFinite(offset) ? -offset * 1000 : null;
  const magnitude = lagMs === null ? null : Math.round(Math.abs(lagMs));
  let summary = 'Estimated lag unavailable';
  if (magnitude === 0) summary = '0 ms estimated lag';
  if (magnitude && lagMs !== null) {
    summary = `Audio about ${magnitude} ms ${lagMs > 0 ? 'behind' : 'ahead of'} lip movement`;
  }

  return (
    <>
      <div className="notice timing-summary-box">
        <span className="micro">ESTIMATED DTW LAG</span>
        <div>
          <strong>{summary}</strong>
        </div>
        <small>
          {magnitude === 0
            ? 'The matched timestamps have a median offset of zero. A delayed clip can also produce this estimate.'
            : 'Median of the matched audio and video timestamps in this upload. This experimental estimate can differ from the actual delay.'}
        </small>
      </div>

      <p className="result-disclaimer">
        {dtwDrove
          ? 'The temporal model uses timing features in its prediction.'
          : 'The classifier gives the Real/Fake label separately.'}
      </p>

      <details className="timing-details">
        <summary>
          <span>Show timing chart</span>
          <svg
            className="chevron"
            width="16"
            height="16"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.8"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <path d="m6 9 6 6 6-6" />
          </svg>
        </summary>

        <div className="timing-details-body">
          <OffsetChart audio={audio} video={video} />
          <p className="chart-caption">
            Positive offsets mean matched audio is later than matched video.
            {typeof timing.max_warp_seconds === 'number' &&
              ` The path search was limited to ±${(timing.max_warp_seconds * 1000).toFixed(0)} ms.`}
            {!!timing.isolated_missing_frames &&
              ` The timing analysis skipped ${timing.isolated_missing_frames} isolated frames with no detected face.`}
          </p>

          {timing.signals && <SignalTimelines signals={timing.signals} />}

          {(timing.cross_correlation?.status === 'experimental_unvalidated' ||
            typeof timing.stream_start_audio_minus_video_seconds === 'number') && (
            <div className="timing-meta-stack">
              {timing.cross_correlation?.status === 'experimental_unvalidated' &&
                typeof timing.cross_correlation.offset_seconds === 'number' && (
                  <div className="timing-meta">
                    <div className="timing-meta-row">
                      <span className="timing-meta-key">Cross-correlation (±4s)</span>
                      <strong className="timing-meta-val mono">
                        {Math.round(Math.abs(timing.cross_correlation.offset_seconds * 1000))} ms{' '}
                        {timing.cross_correlation.offset_seconds >= 0 ? 'audio lag' : 'audio lead'}
                      </strong>
                    </div>
                    <small>
                      Pearson r = {(timing.cross_correlation.correlation ?? 0).toFixed(2)} across wider lag search.
                    </small>
                  </div>
                )}

              {typeof timing.stream_start_audio_minus_video_seconds === 'number' && (
                <StreamStartOffset seconds={timing.stream_start_audio_minus_video_seconds} />
              )}
            </div>
          )}
        </div>
      </details>
    </>
  );
}
