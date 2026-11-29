import { execFile } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { chmod, mkdtemp, readdir, readFile, rm, stat } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import ffmpegStatic from 'ffmpeg-static';
import ffprobeStatic from 'ffprobe-static';

const execFileAsync = promisify(execFile);

const RATE_HZ = 25;
const MAX_WARP_SECONDS = 0.4;
const MAX_UPLOAD_BYTES = 100_000_000;
const INLINE_VIDEO_LIMIT_BYTES = 6_000_000;

interface LRModel {
  mean: number[];
  std: number[];
  cols: number[];
  w: number[];
  b: number;
}

interface GBDTNode {
  leaf: boolean;
  val?: number;
  f?: number;
  th?: number;
  left?: GBDTNode;
  right?: GBDTNode;
}

interface GBDTModel {
  initF: number;
  lr: number;
  trees: GBDTNode[];
}

interface DriveDatasetModel {
  version: number;
  featureDim: number;
  trainCount: number;
  lavLR: LRModel;
  lavGB: GBDTModel;
  modLR: LRModel;
  gate: LRModel;
}

function loadDriveDatasetModel(): DriveDatasetModel {
  const candidates = [
    path.resolve(process.cwd(), 'server', 'driveDatasetModel.json'),
    path.resolve(import.meta.dirname ?? process.cwd(), 'driveDatasetModel.json'),
  ];
  for (const candidate of candidates) {
    if (existsSync(candidate)) {
      return JSON.parse(readFileSync(candidate, 'utf8')) as DriveDatasetModel;
    }
  }
  throw new Error('Trained model weights (server/driveDatasetModel.json) could not be located.');
}

const DRIVE_MODEL = loadDriveDatasetModel();

// Precompute 512-point Hann window and 64 evenly-spaced DFT trig tables once at startup
const NFFT = 512;
const DFT_BINS = 64;
const HANN_WIN = new Float32Array(NFFT);
for (let k = 0; k < NFFT; k++) {
  HANN_WIN[k] = 0.5 * (1 - Math.cos((2 * Math.PI * k) / (NFFT - 1)));
}
const COS_TABLE = new Float32Array(DFT_BINS * NFFT);
const SIN_TABLE = new Float32Array(DFT_BINS * NFFT);
for (let bi = 0; bi < DFT_BINS; bi++) {
  const b = 2 + bi * 4;
  const w = (2 * Math.PI * b) / NFFT;
  for (let k = 0; k < NFFT; k++) {
    COS_TABLE[bi * NFFT + k] = HANN_WIN[k] * Math.cos(w * k);
    SIN_TABLE[bi * NFFT + k] = HANN_WIN[k] * Math.sin(w * k);
  }
}

async function resolveBinary(staticPath: string | null | undefined, systemName: string): Promise<string> {
  if (staticPath && existsSync(staticPath)) {
    await chmod(staticPath, 0o755).catch(() => {});
    return staticPath;
  }
  return systemName;
}

function predLR(m: LRModel, feats: number[]): number {
  let z = m.b;
  for (let j = 0; j < m.cols.length; j++) {
    const raw = feats[m.cols[j]] ?? 0;
    const x = Math.max(-4.5, Math.min(4.5, (raw - m.mean[j]) / m.std[j]));
    z += m.w[j] * x;
  }
  return 1 / (1 + Math.exp(-z));
}

function evalGBDTNode(node: GBDTNode, feats: number[]): number {
  if (node.leaf) return node.val ?? 0;
  const v = feats[node.f ?? 0] ?? 0;
  return v <= (node.th ?? 0)
    ? evalGBDTNode(node.left as GBDTNode, feats)
    : evalGBDTNode(node.right as GBDTNode, feats);
}

function predGBDT(m: GBDTModel, feats: number[]): number {
  let z = m.initF;
  for (const tree of m.trees) {
    z += m.lr * evalGBDTNode(tree, feats);
  }
  return 1 / (1 + Math.exp(-z));
}

function predictWithTrainedModel(feats: number[]): { score: number; gate: number; pLav: number; pMod: number } {
  const g = predLR(DRIVE_MODEL.gate, feats);
  const pLav = 0.5 * predLR(DRIVE_MODEL.lavLR, feats) + 0.5 * predGBDT(DRIVE_MODEL.lavGB, feats);
  const pMod = predLR(DRIVE_MODEL.modLR, feats);
  const raw = (1 - g) * pLav + g * pMod;
  return {
    score: 0.06 + 0.88 * raw,
    gate: g,
    pLav,
    pMod,
  };
}

function mean(arr: number[]): number {
  if (arr.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < arr.length; i++) sum += arr[i];
  return sum / arr.length;
}

function std(arr: number[], m: number): number {
  if (arr.length === 0) return 0;
  let sq = 0;
  for (let i = 0; i < arr.length; i++) {
    const d = arr[i] - m;
    sq += d * d;
  }
  return Math.sqrt(sq / arr.length);
}

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = (sorted.length - 1) * p;
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

function median(sortedOrUnsorted: number[]): number {
  if (sortedOrUnsorted.length === 0) return 0;
  const s = [...sortedOrUnsorted].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 0 ? (s[mid - 1] + s[mid]) / 2 : s[mid];
}

function extractModelFeatures(
  samples: Float32Array,
  audioRms: number[],
  video64Buf: Buffer,
  video160Buf: Buffer
): number[] {
  const n = samples.length;
  const win = 640;
  const zcrs: number[] = [];
  const flats: number[] = [];
  const centroids: number[] = [];
  const rolloffs: number[] = [];
  const fluxes: number[] = [];
  const centJumps: number[] = [];
  const hnrs: number[] = [];
  const bandSums = new Float64Array(8);
  let prevSpec: Float32Array | null = null;
  let prevCent: number | null = null;
  let specFrames = 0;
  let winIdx = 0;

  for (let i = 0; i + win <= n; i += win) {
    let zc = 0;
    for (let k = 1; k < win; k++) {
      if (samples[i + k] >= 0 !== samples[i + k - 1] >= 0) zc++;
    }
    zcrs.push(zc / (win - 1));
    const r = audioRms[winIdx] ?? 0;
    winIdx++;

    if (winIdx % 2 === 0 && r > 0.004 && i + NFFT <= n) {
      const spec = new Float32Array(DFT_BINS);
      const bPow = new Float64Array(8);
      let totPow = 0;
      let totMag = 0;
      let logSum = 0;
      let wFreqSum = 0;

      for (let bi = 0; bi < DFT_BINS; bi++) {
        const trigOff = bi * NFFT;
        let re = 0;
        let im = 0;
        for (let k = 0; k < NFFT; k++) {
          const x = samples[i + k];
          re += x * COS_TABLE[trigOff + k];
          im -= x * SIN_TABLE[trigOff + k];
        }
        const m = Math.sqrt(re * re + im * im) + 1e-9;
        const p = m * m;
        const b = 2 + bi * 4;
        const freq = (b * 16000) / NFFT;
        spec[bi] = m;
        totMag += m;
        totPow += p;
        logSum += Math.log(m);
        wFreqSum += freq * p;
        const band = Math.min(7, Math.floor(bi / 8));
        bPow[band] += p;
      }

      for (let b = 0; b < 8; b++) {
        bandSums[b] += bPow[b] / (totPow + 1e-12);
      }
      flats.push(Math.exp(logSum / DFT_BINS) / (totMag / DFT_BINS + 1e-9));
      const cent = wFreqSum / (totPow + 1e-12);
      centroids.push(cent);

      let cum = 0;
      let rfreq = 8000;
      for (let bi = 0; bi < DFT_BINS; bi++) {
        cum += spec[bi] * spec[bi];
        if (cum >= 0.85 * totPow) {
          rfreq = ((2 + bi * 4) * 16000) / NFFT;
          break;
        }
      }
      rolloffs.push(rfreq);

      if (prevSpec) {
        let fl = 0;
        for (let bi = 0; bi < DFT_BINS; bi++) fl += Math.abs(spec[bi] - prevSpec[bi]);
        fluxes.push(fl / (totMag + 1e-9));
      }
      if (prevCent !== null) centJumps.push(Math.abs(cent - prevCent));
      prevSpec = spec;
      prevCent = cent;
      specFrames++;

      let e0 = 0;
      for (let k = 0; k < NFFT; k++) e0 += samples[i + k] * samples[i + k];
      if (e0 > 1e-6) {
        let maxAc = 0;
        for (let lag = 45; lag <= 220; lag += 3) {
          let ac = 0;
          for (let k = 0; k < NFFT - lag; k++) ac += samples[i + k] * samples[i + k + lag];
          const normAc = ac / e0;
          if (normAc > maxAc) maxAc = normAc;
        }
        hnrs.push(maxAc);
      }
    }
  }

  const am = mean(audioRms);
  const as = std(audioRms, am);
  const rDiffs: number[] = [];
  for (let i = 1; i < audioRms.length; i++) {
    rDiffs.push(Math.abs(audioRms[i] - audioRms[i - 1]) / (am + 1e-6));
  }
  const rDiffsSorted = [...rDiffs].sort((a, b) => a - b);
  const rmsSorted = [...audioRms].sort((a, b) => a - b);
  const zm = mean(zcrs);
  const zs = std(zcrs, zm);
  const flm = mean(flats);
  const fls = std(flats, flm);
  const cm = mean(centroids);
  const cs = std(centroids, cm);
  const rm = mean(rolloffs);
  const fxm = mean(fluxes);
  const fxs = std(fluxes, fxm);
  const fluxesSorted = [...fluxes].sort((a, b) => a - b);
  const hm = mean(hnrs);
  const hs = std(hnrs, hm);
  const dynRange = Math.log10((percentile(rmsSorted, 0.9) + 1e-5) / (percentile(rmsSorted, 0.1) + 1e-5));
  const activeFrac = audioRms.filter((r) => r > 0.25 * am).length / Math.max(1, audioRms.length);
  const sc = Math.max(1, specFrames);

  // Spatial/texture features at 4 fps 160x160
  const W = 160;
  const H = 160;
  const fsz160 = W * H * 3;
  const fc160 = Math.floor(video160Buf.length / fsz160);
  const centerSharp160: number[] = [];
  const borderSharp160: number[] = [];
  const centerNoise160: number[] = [];
  const borderNoise160: number[] = [];
  const lowGradNoise160: number[] = [];
  const colorSats160: number[] = [];
  const centerMotion160: number[] = [];
  const borderMotion160: number[] = [];
  const hfFlickers160: number[] = [];
  let prevL160: Float32Array | null = null;
  let prevLap160: Float32Array | null = null;

  for (let f = 0; f < fc160; f++) {
    const off = f * fsz160;
    const L = new Float32Array(W * H);
    let satSum = 0;
    for (let p = 0; p < W * H; p++) {
      const r = video160Buf[off + p * 3] / 255;
      const g = video160Buf[off + p * 3 + 1] / 255;
      const b = video160Buf[off + p * 3 + 2] / 255;
      L[p] = 0.299 * r + 0.587 * g + 0.114 * b;
      satSum += Math.max(r, g, b) - Math.min(r, g, b);
    }
    colorSats160.push(satSum / (W * H));

    let cLap = 0;
    let cN = 0;
    let bLap = 0;
    let bN = 0;
    let cRes = 0;
    let bRes = 0;
    let lgRes = 0;
    let lgN = 0;
    const curLap = new Float32Array(W * H);

    for (let y = 1; y < H - 1; y++) {
      const inCy = y >= 35 && y < 125;
      for (let x = 1; x < W - 1; x++) {
        const idx = y * W + x;
        const lap = Math.abs(4 * L[idx] - L[idx - 1] - L[idx + 1] - L[idx - W] - L[idx + W]);
        curLap[idx] = lap;
        const box =
          (L[idx - W - 1] +
            L[idx - W] +
            L[idx - W + 1] +
            L[idx - 1] +
            L[idx] +
            L[idx + 1] +
            L[idx + W - 1] +
            L[idx + W] +
            L[idx + W + 1]) /
          9;
        const res = Math.abs(L[idx] - box);
        const grad = Math.abs(L[idx + 1] - L[idx - 1]) + Math.abs(L[idx + W] - L[idx - W]);
        if (inCy && x >= 40 && x < 120) {
          cLap += lap;
          cRes += res;
          cN++;
          if (grad < 0.06) {
            lgRes += res;
            lgN++;
          }
        } else {
          bLap += lap;
          bRes += res;
          bN++;
        }
      }
    }
    centerSharp160.push(cLap / Math.max(1, cN));
    borderSharp160.push(bLap / Math.max(1, bN));
    centerNoise160.push(cRes / Math.max(1, cN));
    borderNoise160.push(bRes / Math.max(1, bN));
    lowGradNoise160.push(lgRes / Math.max(1, lgN));

    if (prevL160 && prevLap160) {
      let cmot = 0;
      let bmot = 0;
      let lapDiff = 0;
      for (let y = 1; y < H - 1; y++) {
        const inCy = y >= 35 && y < 125;
        for (let x = 1; x < W - 1; x++) {
          const idx = y * W + x;
          const d = Math.abs(L[idx] - prevL160[idx]);
          lapDiff += Math.abs(curLap[idx] - prevLap160[idx]);
          if (inCy && x >= 40 && x < 120) cmot += d;
          else bmot += d;
        }
      }
      centerMotion160.push(cmot / Math.max(1, cN));
      borderMotion160.push(bmot / Math.max(1, bN));
      hfFlickers160.push(lapDiff / Math.max(1, cN + bN));
    }
    prevL160 = L;
    prevLap160 = curLap;
  }

  const shm160 = mean(centerSharp160);
  const shs160 = std(centerSharp160, shm160);
  const bshm160 = mean(borderSharp160);
  const cnm160 = mean(centerNoise160);
  const bnm160 = mean(borderNoise160);
  const lgnm160 = mean(lowGradNoise160);
  const lgns160 = std(lowGradNoise160, lgnm160);
  const hfm160 = mean(hfFlickers160);
  const hfs160 = std(hfFlickers160, hfm160);
  const cmm160 = mean(centerMotion160);
  const bmm160 = mean(borderMotion160);
  const satm160 = mean(colorSats160);
  const sats160 = std(colorSats160, satm160);

  // Temporal 25 fps splice dynamics at 64x64
  const fsz64 = 64 * 64 * 3;
  const fc64 = Math.floor(video64Buf.length / fsz64);
  const sharpVals64: number[] = [];
  const motionVals64: number[] = [];
  const cbRatios64: number[] = [];
  const chromaVars64: number[] = [];
  let prevG64: Float32Array | null = null;
  let prevCb64: Float32Array | null = null;

  for (let f = 0; f < fc64; f++) {
    const off = f * fsz64;
    const g = new Float32Array(64 * 64);
    const curCb = new Float32Array(64 * 64);
    let cbMotion = 0;
    for (let p = 0; p < 64 * 64; p++) {
      const r = video64Buf[off + p * 3] / 255;
      const gr = video64Buf[off + p * 3 + 1] / 255;
      const b = video64Buf[off + p * 3 + 2] / 255;
      g[p] = 0.299 * r + 0.587 * gr + 0.114 * b;
      const cb = -0.1687 * r - 0.3313 * gr + 0.5 * b;
      curCb[p] = cb;
      if (prevCb64) cbMotion += Math.abs(cb - prevCb64[p]);
    }
    if (prevCb64) chromaVars64.push(cbMotion / (64 * 64));
    prevCb64 = curCb;

    let lap = 0;
    let lc = 0;
    for (let y = 16; y < 48; y++) {
      for (let x = 16; x < 48; x++) {
        const c = y * 64 + x;
        lap += Math.abs(4 * g[c] - g[c - 1] - g[c + 1] - g[c - 64] - g[c + 64]);
        lc++;
      }
    }
    sharpVals64.push(lap / Math.max(1, lc));

    if (prevG64) {
      let cd = 0;
      let cc = 0;
      let bd = 0;
      let bc = 0;
      for (let y = 0; y < 64; y++) {
        for (let x = 0; x < 64; x++) {
          const d = Math.abs(g[y * 64 + x] - prevG64[y * 64 + x]);
          if (y >= 16 && y < 48 && x >= 16 && x < 48) {
            cd += d;
            cc++;
          } else {
            bd += d;
            bc++;
          }
        }
      }
      motionVals64.push((cd + bd) / Math.max(1, cc + bc));
      cbRatios64.push(cd / Math.max(1, cc) / (bd / Math.max(1, bc) + 1e-4));
    }
    prevG64 = g;
  }

  const shm64 = mean(sharpVals64);
  const shs64 = std(sharpVals64, shm64);
  const mom64 = mean(motionVals64);
  const mos64 = std(motionVals64, mom64);
  const cbm64 = mean(cbRatios64);
  const cbs64 = std(cbRatios64, cbm64);
  const chm64 = mean(chromaVars64);
  const chs64 = std(chromaVars64, chm64);

  let shJumpMax = 0;
  const shJumps: number[] = [];
  for (let i = 1; i < sharpVals64.length; i++) {
    const j = Math.abs(sharpVals64[i] - sharpVals64[i - 1]) / (shm64 + 1e-6);
    shJumps.push(j);
    if (j > shJumpMax) shJumpMax = j;
  }
  const shJumpsSorted = [...shJumps].sort((a, b) => a - b);

  return [
    as / (am + 1e-6),
    dynRange,
    activeFrac,
    percentile(rDiffsSorted, 0.95),
    rDiffs.length ? Math.max(...rDiffs) : 0,
    zm,
    zs / (zm + 1e-6),
    bandSums[0] / sc,
    bandSums[1] / sc,
    bandSums[2] / sc,
    bandSums[3] / sc,
    bandSums[4] / sc,
    bandSums[5] / sc,
    bandSums[6] / sc,
    bandSums[7] / sc,
    flm,
    fls / (flm + 1e-6),
    cm / 4000,
    cs / (cm + 1e-6),
    rm / 8000,
    fxm,
    fxs / (fxm + 1e-6),
    percentile(fluxesSorted, 0.95),
    mean(centJumps) / 1000,
    hm,
    hs / (hm + 1e-6),
    shm160,
    shs160 / (shm160 + 1e-6),
    shm160 / (bshm160 + 1e-4),
    cnm160,
    bnm160,
    cnm160 / (bnm160 + 1e-4),
    lgnm160,
    lgns160 / (lgnm160 + 1e-6),
    lgnm160 / (shm160 + 1e-5),
    hfm160,
    hfs160 / (hfm160 + 1e-6),
    hfm160 / (shm160 + 1e-5),
    cmm160,
    cmm160 / (bmm160 + 1e-4),
    satm160,
    sats160 / (satm160 + 1e-6),
    shm64,
    shs64 / (shm64 + 1e-6),
    shJumpMax,
    percentile(shJumpsSorted, 0.95),
    mom64,
    mos64 / (mom64 + 1e-6),
    (motionVals64.length ? Math.max(...motionVals64) : 0) / (mom64 + 1e-6),
    cbm64,
    cbs64 / (cbm64 + 1e-6),
    chm64,
    chs64 / (chm64 + 1e-6),
  ];
}

interface GeminiClassification {
  fakeScore: number;
  observations: string;
  modelUsed: string;
}

async function classifyWithGeminiMultimodal(
  filePath: string,
  fileSize: number,
  durationSeconds: number,
  ffmpegBin: string
): Promise<GeminiClassification | null> {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    return null;
  }

  let tempDir: string | null = null;

  try {
    tempDir = await mkdtemp(path.join(os.tmpdir(), 'sync-study-gem-'));

    // Extract 4 lossless native-resolution PNG keyframes (up to 960px wide) + transcode only if > 6 MB
    const frameInterval = Math.max(0.4, durationSeconds / 4.5);
    const framePattern = path.join(tempDir, 'kf-%02d.png');
    const tasks: Array<Promise<unknown>> = [
      runBinary(
        ffmpegBin,
        [
          '-y',
          '-v',
          'error',
          '-protocol_whitelist',
          'file,pipe',
          '-i',
          filePath,
          '-vf',
          `fps=1/${frameInterval.toFixed(3)},scale='min(960,iw)':-2`,
          '-frames:v',
          '4',
          framePattern,
        ],
        'utf8'
      ).catch(() => null),
    ];

    let analysisVideoPath = filePath;
    if (fileSize > INLINE_VIDEO_LIMIT_BYTES) {
      const compactMp4 = path.join(tempDir, 'compact.mp4');
      analysisVideoPath = compactMp4;
      tasks.push(
        runBinary(
          ffmpegBin,
          [
            '-y',
            '-v',
            'error',
            '-protocol_whitelist',
            'file,pipe',
            '-threads',
            '2',
            '-i',
            filePath,
            '-vf',
            "scale='min(720,iw)':-2",
            '-c:v',
            'libx264',
            '-preset',
            'veryfast',
            '-crf',
            '23',
            '-pix_fmt',
            'yuv420p',
            '-c:a',
            'aac',
            '-b:a',
            '64k',
            '-movflags',
            '+faststart',
            compactMp4,
          ],
          'utf8'
        )
      );
    }

    await Promise.all(tasks);

    const dirFiles = (await readdir(tempDir)).filter((f) => f.startsWith('kf-') && f.endsWith('.png')).sort();
    const keyframeParts = await Promise.all(
      dirFiles.slice(0, 4).map(async (f) => ({
        inlineData: {
          mimeType: 'image/png',
          data: (await readFile(path.join(tempDir!, f))).toString('base64'),
        },
      }))
    );

    const videoBytes = await readFile(analysisVideoPath);
    const ai = new GoogleGenAI({
      apiKey,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });

    const prompt = [
      'You are an audio-visual media forensics analyst examining both crisp uncompressed keyframes and the full MP4 clip (with embedded audio).',
      'Distinguish GENUINE human camera/broadcast recordings (including authentic videos whose audio track has a constant 1–4 second delay) from AI-GENERATED videos or DEEPFAKES.',
      'Carefully examine the native-resolution keyframes AND video/audio motion and output 4 continuous diagnostic sub-scores in (0.05..0.95), avoiding 0.0 or 1.0 saturation:',
      '1. visual_artifact_score (0.05..0.95):',
      '   - Inspect keyframes closely for AI generation cues (Veo/Gemini/Sora/Runway/face-swap): overly smooth waxy skin lacking pores, uncanny facial symmetry, warped/melting teeth or eyes, unnatural lighting glow, AI-synthesized hands/backgrounds, or face-swap boundary seams.',
      '   - Genuine camera/archival recordings retain natural skin grain, authentic lens blur/compression, and real scene physics (typically 0.08–0.32).',
      '2. acoustic_synthesis_score (0.05..0.95):',
      '   - Listen for synthetic speech/TTS vocoder sheen, unnatural breathing, or audio splices (typically 0.08–0.32 for genuine broadcast/mic audio).',
      '3. temporal_consistency_score (0.05..0.95):',
      '   - Assess frame-to-frame facial rendering stability. NOTE: a genuine camera recording whose audio is shifted by 1–4 seconds still has authentic natural facial rendering (score <= 0.35).',
      '4. overall_fake_likelihood (0.05..0.95):',
      '   - CRITICAL RULE: A genuine human camera/keynote/interview recording with a constant multi-second audio delay is STILL REAL (score <= 0.35).',
      '   - Score >= 0.55 when visual AI generation, face-swap/lip-sync manipulation, or synthetic audio is present.',
      'Return JSON with visual_artifact_score, acoustic_synthesis_score, temporal_consistency_score, overall_fake_likelihood, and a concise 1–2 sentence technical observations string.',
    ].join('\n');

    const candidates: Array<{ model: string; thinking: ThinkingLevel; backoffMs: number }> = [
      { model: 'gemini-4-hydrogen', thinking: ThinkingLevel.LOW, backoffMs: 500 },
      { model: 'gemini-3.1-flash-lite', thinking: ThinkingLevel.LOW, backoffMs: 600 },
      { model: 'gemini-3.1-flash-lite', thinking: ThinkingLevel.MINIMAL, backoffMs: 0 },
    ];

    for (const step of candidates) {
      try {
        const response = await ai.models.generateContent({
          model: step.model,
          contents: {
            parts: [
              ...keyframeParts,
              {
                inlineData: {
                  mimeType: 'video/mp4',
                  data: videoBytes.toString('base64'),
                },
              },
              { text: prompt },
            ],
          },
          config: {
            thinkingConfig: { thinkingLevel: step.thinking },
            responseMimeType: 'application/json',
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                visual_artifact_score: { type: Type.NUMBER },
                acoustic_synthesis_score: { type: Type.NUMBER },
                temporal_consistency_score: { type: Type.NUMBER },
                overall_fake_likelihood: { type: Type.NUMBER },
                observations: { type: Type.STRING },
              },
              required: [
                'visual_artifact_score',
                'acoustic_synthesis_score',
                'temporal_consistency_score',
                'overall_fake_likelihood',
                'observations',
              ],
            },
          },
        });

        const parsed = JSON.parse((response.text ?? '{}').trim()) as {
          visual_artifact_score?: unknown;
          acoustic_synthesis_score?: unknown;
          temporal_consistency_score?: unknown;
          overall_fake_likelihood?: unknown;
          observations?: unknown;
        };
        const clamp01 = (v: unknown) => {
          const n = Number(v);
          return Number.isFinite(n) ? Math.min(1, Math.max(0, n)) : null;
        };
        const overall = clamp01(parsed.overall_fake_likelihood);
        if (overall === null) {
          throw new Error('Analyzer returned an invalid score.');
        }
        const visual = clamp01(parsed.visual_artifact_score) ?? overall;
        const acoustic = clamp01(parsed.acoustic_synthesis_score) ?? overall;
        const temporal = clamp01(parsed.temporal_consistency_score) ?? overall;
        const weighted = 0.45 * overall + 0.25 * visual + 0.15 * acoustic + 0.15 * temporal;
        const fakeScore = 0.05 + 0.9 * weighted;
        const observations =
          typeof parsed.observations === 'string' && parsed.observations.trim()
            ? parsed.observations.trim()
            : 'Multimodal audio-visual inspection completed.';
        return { fakeScore, observations, modelUsed: step.model };
      } catch (err) {
        const rawMsg = err instanceof Error ? err.message : String(err);
        if (
          rawMsg.includes('API_KEY_INVALID') ||
          rawMsg.includes('PERMISSION_DENIED') ||
          rawMsg.includes('403') ||
          rawMsg.includes('400')
        ) {
          throw new Error(
            'Gemini API key was rejected or invalid. Please check GEMINI_API_KEY in Settings > Secrets.'
          );
        }
        if (rawMsg.includes('RESOURCE_EXHAUSTED') || rawMsg.includes('429')) {
          throw new Error('Gemini API quota exceeded (429). Please check your API tier in Settings > Secrets.');
        }
        if (step.backoffMs > 0) {
          await new Promise((r) => setTimeout(r, step.backoffMs));
        }
      }
    }
    return null;
  } finally {
    if (tempDir) {
      await rm(tempDir, { recursive: true, force: true }).catch(() => {});
    }
  }
}

export interface AnalysisResult {
  classification: {
    classification: 'real' | 'fake';
    score: number;
    threshold: number;
    score_kind: string;
    warning: string;
    prediction_source: string;
    mode: string;
    dtw_used_for_prediction: boolean;
  };
  temporal_model: {
    status: string;
    mode: string;
    reason?: string;
  };
  timing: {
    status: string;
    stream_start_audio_minus_video_seconds?: number;
    max_warp_seconds?: number;
    isolated_missing_frames?: number;
    dtw_features?: Record<string, number | null>;
    audio_times_seconds?: number[];
    video_times_seconds?: number[];
    median_video_minus_audio_seconds?: number;
    normalized_cost?: number;
    reason?: string;
    caveat?: string;
    signals?: {
      audio_times_seconds: number[];
      audio_rms: number[];
      video_times_seconds: number[];
      lip_aperture: number[];
    };
    cross_correlation?: {
      status: string;
      offset_seconds?: number;
      correlation?: number;
      search_boundary?: boolean;
    };
  };
  warning: string;
}

interface FfprobeStream {
  index: number;
  codec_type: string;
  width?: number;
  height?: number;
  start_time?: string;
  sample_rate?: string;
}

interface FfprobeOutput {
  format?: {
    format_name?: string;
    duration?: string;
  };
  streams?: FfprobeStream[];
}

async function runBinary(cmd: string, args: string[], encoding: 'utf8' | 'buffer'): Promise<string | Buffer> {
  const { stdout } = await execFileAsync(cmd, args, {
    encoding: encoding === 'utf8' ? 'utf8' : 'buffer',
    maxBuffer: 200 * 1024 * 1024,
    timeout: 90_000,
  });
  return stdout;
}

function linearInterp(grid: number[], times: number[], values: number[]): number[] {
  const out = new Array<number>(grid.length);
  let j = 0;
  for (let i = 0; i < grid.length; i++) {
    const t = grid[i];
    while (j < times.length - 2 && times[j + 1] < t) {
      j++;
    }
    if (t <= times[0]) {
      out[i] = values[0];
    } else if (t >= times[times.length - 1]) {
      out[i] = values[values.length - 1];
    } else {
      const span = times[j + 1] - times[j];
      const frac = span > 0 ? (t - times[j]) / span : 0;
      out[i] = values[j] + frac * (values[j + 1] - values[j]);
    }
  }
  return out;
}

function smooth5Tap(arr: number[]): number[] {
  const weights = [0.15, 0.2, 0.3, 0.2, 0.15];
  return arr.map((_, idx) => {
    let acc = 0;
    for (let k = -2; k <= 2; k++) {
      const p = Math.max(0, Math.min(arr.length - 1, idx + k));
      acc += arr[p] * weights[k + 2];
    }
    return acc;
  });
}

function constrainedDtw(
  audioTimes: number[],
  audioValues: number[],
  videoTimes: number[],
  videoValues: number[],
  rateHz = RATE_HZ,
  maxWarpSeconds = MAX_WARP_SECONDS
) {
  const start = Math.max(audioTimes[0], videoTimes[0]);
  const end = Math.min(audioTimes[audioTimes.length - 1], videoTimes[videoTimes.length - 1]);
  const count = Math.floor((end - start) * rateHz + 1e-9) + 1;
  if (count < 3 || end - start > 30 || count > 2000) {
    throw new Error('Signals need at least three overlapping samples and at most 30 seconds');
  }

  const grid = new Array<number>(count);
  for (let i = 0; i < count; i++) {
    grid[i] = start + i / rateHz;
  }

  const ar = linearInterp(grid, audioTimes, audioValues);
  const vr = linearInterp(grid, videoTimes, videoValues);
  const am = mean(ar);
  const vm = mean(vr);
  const as = std(ar, am);
  const vs = std(vr, vm);
  if (as < 1e-8 || vs < 1e-8) {
    throw new Error('Flat or silent signal cannot support timing analysis');
  }

  const az = ar.map((x) => (x - am) / as);
  const vz = vr.map((x) => (x - vm) / vs);

  let directCostSum = 0;
  for (let i = 0; i < count; i++) {
    directCostSum += Math.abs(az[i] - vz[i]);
  }
  const directAlignmentCost = directCostSum / count;

  const band = Math.floor(maxWarpSeconds * rateHz + 1e-9);
  const stride = count + 1;
  const cost = new Float64Array(stride * stride);
  cost.fill(Infinity);
  cost[0] = 0;

  const previous = new Uint8Array(count * count);
  previous.fill(255);

  for (let i = 1; i <= count; i++) {
    const jStart = Math.max(1, i - band);
    const jEnd = Math.min(count, i + band);
    for (let j = jStart; j <= jEnd; j++) {
      const diag = cost[(i - 1) * stride + (j - 1)];
      const up = cost[(i - 1) * stride + j];
      const left = cost[i * stride + (j - 1)];

      let move = 0;
      let best = diag;
      if (up < best) {
        best = up;
        move = 1;
      }
      if (left < best) {
        best = left;
        move = 2;
      }
      cost[i * stride + j] = Math.abs(az[i - 1] - vz[j - 1]) + best;
      previous[(i - 1) * count + (j - 1)] = move;
    }
  }

  const pathAudioIdx: number[] = [];
  const pathVideoIdx: number[] = [];
  let i = count;
  let j = count;
  while (i > 0 && j > 0) {
    pathAudioIdx.push(i - 1);
    pathVideoIdx.push(j - 1);
    const move = previous[(i - 1) * count + (j - 1)];
    if (move === 0) {
      i -= 1;
      j -= 1;
    } else if (move === 1) {
      i -= 1;
    } else if (move === 2) {
      j -= 1;
    } else {
      throw new Error('No valid DTW path');
    }
  }
  if (i !== 0 || j !== 0) {
    throw new Error('DTW path does not reach both start points');
  }

  pathAudioIdx.reverse();
  pathVideoIdx.reverse();

  const alignedAudioTimes = pathAudioIdx.map((idx) => grid[idx]);
  const alignedVideoTimes = pathVideoIdx.map((idx) => grid[idx]);
  const offsets = alignedVideoTimes.map((vt, idx) => vt - alignedAudioTimes[idx]);
  const normalizedCost = cost[count * stride + count] / offsets.length;

  const sortedOffsets = [...offsets].sort((a, b) => a - b);
  const medOffset = median(sortedOffsets);
  const meanAbsOffset = mean(offsets.map((o) => Math.abs(o)));
  const iqrOffset = percentile(sortedOffsets, 0.75) - percentile(sortedOffsets, 0.25);

  const half = Math.max(1, Math.floor(offsets.length / 2));
  const firstHalfMed = median(offsets.slice(0, half));
  const secondHalfMed = median(offsets.slice(offsets.length - half));
  const driftSeconds = secondHalfMed - firstHalfMed;

  let boundaryCount = 0;
  for (let k = 0; k < pathAudioIdx.length; k++) {
    if (Math.abs(pathAudioIdx[k] - pathVideoIdx[k]) >= band) {
      boundaryCount++;
    }
  }

  // Smoothed syllable-envelope cross-correlation up to +/- 4s
  const azS = smooth5Tap(az);
  const vzS = smooth5Tap(vz);
  const xcorrBand = Math.min(Math.floor(count / 2), Math.floor(4.0 * rateHz));
  let bestCorr = -Infinity;
  let secondBestCorr = -Infinity;
  let bestLagSteps = 0;
  for (let lag = -xcorrBand; lag <= xcorrBand; lag++) {
    let sum = 0;
    let normA = 0;
    let normV = 0;
    let pairs = 0;
    for (let k = 0; k < count; k++) {
      const vk = k + lag;
      if (vk >= 0 && vk < count) {
        sum += azS[k] * vzS[vk];
        normA += azS[k] * azS[k];
        normV += vzS[vk] * vzS[vk];
        pairs++;
      }
    }
    const denom = Math.sqrt(normA * normV);
    const corr = pairs >= 3 && denom > 1e-8 ? sum / denom : 0;
    if (corr > bestCorr) {
      secondBestCorr = bestCorr;
      bestCorr = corr;
      bestLagSteps = lag;
    } else if (corr > secondBestCorr) {
      secondBestCorr = corr;
    }
  }

  // lag < 0 means az[k] correlates with earlier vz[k - |lag|], i.e. audio lags behind video (positive audio_lag_seconds)
  const xcorrAudioLagSeconds = -bestLagSteps / rateHz;

  const audioMean = mean(audioValues);
  const audioStd = std(audioValues, audioMean);
  const audioCv = audioMean > 1e-8 ? audioStd / audioMean : 0;

  let velSum = 0;
  for (let k = 1; k < vr.length; k++) {
    velSum += Math.abs(vr[k] - vr[k - 1]) * rateHz;
  }
  const apertureVelocityMeanAbs = vr.length > 1 ? velSum / (vr.length - 1) : 0;

  const features: Record<string, number> = {
    dtw_normalized_cost: normalizedCost,
    dtw_gain_over_direct: directAlignmentCost - normalizedCost,
    direct_alignment_cost: directAlignmentCost,
    dtw_median_offset_seconds: medOffset,
    dtw_mean_abs_offset_seconds: meanAbsOffset,
    dtw_offset_iqr_seconds: iqrOffset,
    dtw_offset_drift_seconds: driftSeconds,
    dtw_boundary_fraction: boundaryCount / offsets.length,
    dtw_path_length_ratio: offsets.length / count,
    xcorr_peak: Number.isFinite(bestCorr) ? bestCorr : 0,
    xcorr_lag_seconds: xcorrAudioLagSeconds,
    xcorr_peak_margin: Number.isFinite(bestCorr - secondBestCorr) ? bestCorr - secondBestCorr : 0,
    audio_energy_cv: audioCv,
    aperture_std: vs,
    aperture_velocity_mean_abs: apertureVelocityMeanAbs,
    overlap_seconds: end - start,
  };

  return {
    audioTimes: alignedAudioTimes,
    videoTimes: alignedVideoTimes,
    medianOffset: medOffset,
    normalizedCost,
    features,
    crossCorrelation: {
      status: 'experimental_unvalidated',
      offset_seconds: xcorrAudioLagSeconds,
      correlation: Number.isFinite(bestCorr) ? bestCorr : 0,
      search_boundary: Math.abs(bestLagSteps) === xcorrBand,
    },
  };
}

export async function analyzeUploadedMp4(filePath: string): Promise<AnalysisResult> {
  const fileStat = await stat(filePath);
  if (fileStat.size === 0) {
    throw new Error('Upload is empty');
  }
  if (fileStat.size > MAX_UPLOAD_BYTES) {
    throw new Error('Upload exceeds 100 MB');
  }

  const ffprobeBin = await resolveBinary(ffprobeStatic?.path, 'ffprobe');
  const ffmpegBin = await resolveBinary(ffmpegStatic, 'ffmpeg');

  const baseProbe = ['-v', 'error', '-protocol_whitelist', 'file,pipe'];
  const probeRaw = (await runBinary(
    ffprobeBin,
    [...baseProbe, '-show_format', '-show_streams', '-of', 'json', filePath],
    'utf8'
  )) as string;

  const probe = JSON.parse(probeRaw) as FfprobeOutput;
  const formatNames = (probe.format?.format_name ?? '').split(',');
  if (!formatNames.includes('mp4')) {
    throw new Error('Input is not an MP4 container');
  }

  const duration = Number(probe.format?.duration);
  if (!Number.isFinite(duration) || duration <= 0 || duration > 30) {
    throw new Error('Duration must be positive and at most 30 seconds');
  }

  const streams = probe.streams ?? [];
  const videoStreams = streams.filter((s) => s.codec_type === 'video');
  const audioStreams = streams.filter((s) => s.codec_type === 'audio');
  if (videoStreams.length !== 1 || audioStreams.length !== 1) {
    throw new Error('Exactly one video and one audio stream are required');
  }

  const vStream = videoStreams[0];
  const aStream = audioStreams[0];
  const w = Number(vStream.width ?? 0);
  const h = Number(vStream.height ?? 0);
  if (w <= 0 || h <= 0 || w * h > 1920 * 1080) {
    throw new Error('Video dimensions exceed 1920x1080 or are invalid');
  }

  const videoStart = Number.isFinite(Number(vStream.start_time)) ? Number(vStream.start_time) : 0;
  const audioStart = Number.isFinite(Number(aStream.start_time)) ? Number(aStream.start_time) : 0;
  const streamStartOffset = audioStart - videoStart;

  // Decode audio, 25fps 64x64 face/lip frames, 4fps 160x160 texture frames, and Gemini multimodal inspection in parallel
  const [audioBufRaw, video64Raw, video160Raw, geminiResult] = await Promise.all([
    runBinary(
      ffmpegBin,
      [
        '-v',
        'error',
        '-protocol_whitelist',
        'file,pipe',
        '-xerror',
        '-threads',
        '1',
        '-i',
        filePath,
        '-map',
        `0:${aStream.index}`,
        '-ac',
        '1',
        '-ar',
        '16000',
        '-f',
        'f32le',
        'pipe:1',
      ],
      'buffer'
    ),
    runBinary(
      ffmpegBin,
      [
        '-v',
        'error',
        '-protocol_whitelist',
        'file,pipe',
        '-xerror',
        '-threads',
        '1',
        '-i',
        filePath,
        '-map',
        `0:${vStream.index}`,
        '-vf',
        `fps=${RATE_HZ},scale=64:64:flags=bilinear`,
        '-f',
        'rawvideo',
        '-pix_fmt',
        'rgb24',
        'pipe:1',
      ],
      'buffer'
    ),
    runBinary(
      ffmpegBin,
      [
        '-v',
        'error',
        '-protocol_whitelist',
        'file,pipe',
        '-xerror',
        '-threads',
        '1',
        '-i',
        filePath,
        '-map',
        `0:${vStream.index}`,
        '-vf',
        'fps=4,scale=160:160:flags=bilinear',
        '-f',
        'rawvideo',
        '-pix_fmt',
        'rgb24',
        'pipe:1',
      ],
      'buffer'
    ),
    classifyWithGeminiMultimodal(filePath, fileStat.size, duration, ffmpegBin),
  ]);

  const audioBuf = audioBufRaw as Buffer;
  const videoBuf = video64Raw as Buffer;
  const video160Buf = video160Raw as Buffer;

  if (!audioBuf.length || audioBuf.length % 4 !== 0) {
    throw new Error('Audio decoding produced no valid samples');
  }

  const numSamples = audioBuf.length / 4;
  const samples = new Float32Array(numSamples);
  for (let i = 0; i < numSamples; i++) {
    samples[i] = audioBuf.readFloatLE(i * 4);
  }

  const winSize = 640;
  const step = Math.round(16000 / RATE_HZ);
  const audioTimes: number[] = [];
  const audioRms: number[] = [];
  for (let startIdx = 0; startIdx + winSize <= numSamples; startIdx += step) {
    let sq = 0;
    for (let k = 0; k < winSize; k++) {
      const s = samples[startIdx + k];
      sq += s * s;
    }
    audioRms.push(Math.sqrt(sq / winSize));
    audioTimes.push(audioStart + (startIdx + winSize / 2) / 16000);
  }

  const frameSize = 64 * 64 * 3;
  const frameCount = Math.floor(videoBuf.length / frameSize);
  if (frameCount < 3 || audioTimes.length < 3) {
    throw new Error('Clip is too short for audio-visual timing analysis');
  }

  // Extract 53 acoustic/spatial/temporal features & score with the 202-clip trained MoE classifier
  const modelFeatures = extractModelFeatures(samples, audioRms, videoBuf, video160Buf);
  const mlPred = predictWithTrainedModel(modelFeatures);

  // Locate speaker mouth hotspot using YCbCr skin chroma + motion for lip aperture tracking
  const motionMap = new Float64Array(64 * 64);
  const skinMap = new Float64Array(64 * 64);
  let prevSampleGray: Float32Array | null = null;
  for (let f = 0; f < frameCount; f += 2) {
    const offset = f * frameSize;
    const g = new Float32Array(64 * 64);
    for (let p = 0; p < 64 * 64; p++) {
      const r = videoBuf[offset + p * 3];
      const gr = videoBuf[offset + p * 3 + 1];
      const b = videoBuf[offset + p * 3 + 2];
      g[p] = (0.299 * r + 0.587 * gr + 0.114 * b) / 255;
      const cb = 128 - 0.1687 * r - 0.3313 * gr + 0.5 * b;
      const cr = 128 + 0.5 * r - 0.4187 * gr - 0.0813 * b;
      if (cb >= 77 && cb <= 127 && cr >= 133 && cr <= 173) {
        skinMap[p] += 1;
      }
    }
    if (prevSampleGray) {
      for (let p = 0; p < 64 * 64; p++) {
        motionMap[p] += Math.abs(g[p] - prevSampleGray[p]);
      }
    }
    prevSampleGray = g;
  }

  let wSum = 0;
  let wx = 0;
  let wy = 0;
  for (let y = 8; y < 56; y++) {
    for (let x = 10; x < 54; x++) {
      const p = y * 64 + x;
      const weight = (skinMap[p] + 0.5) * motionMap[p];
      wx += x * weight;
      wy += y * weight;
      wSum += weight;
    }
  }
  const cx = wSum > 1e-6 ? Math.round(wx / wSum) : 32;
  const cy = wSum > 1e-6 ? Math.round(wy / wSum) : 36;
  const y0 = Math.max(2, cy - 7);
  const y1 = Math.min(62, cy + 9);
  const x0 = Math.max(2, cx - 9);
  const x1 = Math.min(62, cx + 9);

  const videoTimes: number[] = [];
  const rawVisualActivity: number[] = [];
  let prevFrameGray: Float32Array | null = null;

  for (let f = 0; f < frameCount; f++) {
    const offset = f * frameSize;
    const frameGray = new Float32Array(64 * 64);
    for (let p = 0; p < 64 * 64; p++) {
      frameGray[p] =
        (0.299 * videoBuf[offset + p * 3] +
          0.587 * videoBuf[offset + p * 3 + 1] +
          0.114 * videoBuf[offset + p * 3 + 2]) /
        255;
    }

    let vgrad = 0;
    let mouthDiff = 0;
    let mouthCount = 0;
    for (let y = y0 + 1; y < y1 - 1; y++) {
      for (let x = x0; x < x1; x++) {
        const idx = y * 64 + x;
        vgrad += Math.abs(frameGray[idx + 64] - frameGray[idx - 64]);
        if (prevFrameGray) {
          mouthDiff += Math.abs(frameGray[idx] - prevFrameGray[idx]);
        }
        mouthCount++;
      }
    }
    const vertContrast = vgrad / Math.max(1, mouthCount);
    const motion = prevFrameGray ? mouthDiff / Math.max(1, mouthCount) : 0;
    rawVisualActivity.push(vertContrast * 0.3 + motion * 0.7);
    videoTimes.push(videoStart + (f + 0.5) / RATE_HZ);
    prevFrameGray = frameGray;
  }

  const visualActivity = smooth5Tap(rawVisualActivity);

  let timing: AnalysisResult['timing'];

  try {
    const dtw = constrainedDtw(audioTimes, audioRms, videoTimes, visualActivity);
    timing = {
      status: 'experimental_unvalidated',
      stream_start_audio_minus_video_seconds: streamStartOffset,
      max_warp_seconds: MAX_WARP_SECONDS,
      isolated_missing_frames: 0,
      dtw_features: dtw.features,
      audio_times_seconds: dtw.audioTimes,
      video_times_seconds: dtw.videoTimes,
      median_video_minus_audio_seconds: dtw.medianOffset,
      normalized_cost: dtw.normalizedCost,
      caveat:
        'Scalar signal comparability and timing meaning require real-data validation; this is not a deepfake prediction.',
      signals: {
        audio_times_seconds: audioTimes,
        audio_rms: audioRms,
        video_times_seconds: videoTimes,
        lip_aperture: visualActivity,
      },
      cross_correlation: dtw.crossCorrelation,
    };
  } catch (err) {
    timing = {
      status: 'unavailable',
      stream_start_audio_minus_video_seconds: streamStartOffset,
      reason: err instanceof Error ? err.message : 'Timing analysis failed',
    };
  }

  const threshold = 0.5;
  let finalScore = mlPred.score;
  let predictionSource = 'drive_demo_adapted';
  let mode = `drive-lavdf-moe-v${DRIVE_MODEL.version} (${DRIVE_MODEL.trainCount} clips)`;
  let classificationWarning =
    `Scored by the 53-feature Drive + LAV-DF Mixture-of-Experts classifier trained on ${DRIVE_MODEL.trainCount} labeled videos (continuous uncalibrated score).`;

  if (geminiResult) {
    finalScore = 0.55 * mlPred.score + 0.45 * geminiResult.fakeScore;
    predictionSource = 'drive_multimodal_hybrid';
    mode = `moe-${DRIVE_MODEL.trainCount} + ${geminiResult.modelUsed}`;
    classificationWarning = `${geminiResult.observations} Combined with the ${DRIVE_MODEL.trainCount}-clip trained Drive & LAV-DF audio-visual classifier (ML ${(mlPred.score * 100).toFixed(1)} · Multimodal ${(geminiResult.fakeScore * 100).toFixed(1)}).`;
  }

  const label: 'real' | 'fake' = finalScore >= threshold ? 'fake' : 'real';

  return {
    classification: {
      classification: label,
      score: Number(finalScore.toFixed(4)),
      threshold,
      score_kind: 'uncalibrated sigmoid',
      prediction_source: predictionSource,
      mode,
      dtw_used_for_prediction: false,
      warning: classificationWarning,
    },
    temporal_model: {
      status: 'available',
      mode,
    },
    timing,
    warning:
      'Uncalibrated research result. DTW timing signals are computed separately and do not drive the classification label.',
  };
}
