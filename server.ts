import 'dotenv/config';
import { randomBytes } from 'node:crypto';
import { createWriteStream } from 'node:fs';
import { mkdir, unlink } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import express from 'express';
import type { Request, Response } from 'express';
import { analyzeUploadedMp4, type AnalysisResult } from './server/mediaAnalysis.ts';

interface JobRecord {
  status: 'queued' | 'processing' | 'interrupted' | 'failed' | 'completed_research_only';
  error?: string;
  result?: AnalysisResult;
}

const MAX_UPLOAD_BYTES = 100_000_000;
const MAX_CONCURRENT_JOBS = 2;
const PORT = Number(process.env.PORT) || 3000;
const UPLOAD_DIR = path.join(os.tmpdir(), 'sync-study-uploads');
const JOBS = new Map<string, JobRecord>();
let activeWorkers = 0;

function isValidJobId(jobId: string): boolean {
  return /^[a-f0-9]{32}$/.test(jobId);
}

async function processJob(jobId: string, uploadPath: string): Promise<void> {
  JOBS.set(jobId, { status: 'processing' });
  try {
    const result = await analyzeUploadedMp4(uploadPath);
    JOBS.set(jobId, { status: 'completed_research_only', result });
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Analysis failed';
    JOBS.set(jobId, { status: 'failed', error: message });
  } finally {
    activeWorkers = Math.max(0, activeWorkers - 1);
    await unlink(uploadPath).catch(() => {});
  }
}

async function createServer(): Promise<void> {
  await mkdir(UPLOAD_DIR, { recursive: true });

  const app = express();
  app.disable('x-powered-by');

  app.get('/healthz', (_req: Request, res: Response) => {
    res.json({ status: 'ok' });
  });

  app.get('/api/health', (_req: Request, res: Response) => {
    res.setHeader('Cache-Control', 'no-store');
    res.json({
      service: 'available',
      model: 'configured_unverified',
      dtw_in_prediction: false,
      access: 'hosted',
      note: 'Hosted web deployment. Multimodal audio-visual analysis runs server-side; FFmpeg signal extraction and constrained DTW run separately as an experimental timing panel.',
    });
  });

  app.post('/api/jobs', async (req: Request, res: Response) => {
    const contentType = (req.headers['content-type'] ?? '').split(';')[0].trim().toLowerCase();
    if (contentType !== 'video/mp4' && contentType !== 'application/octet-stream') {
      res.status(415).json({ detail: 'Send MP4 bytes as video/mp4' });
      return;
    }

    const contentLengthHeader = req.headers['content-length'];
    if (contentLengthHeader !== undefined) {
      if (!/^\d+$/.test(contentLengthHeader) || Number(contentLengthHeader) > MAX_UPLOAD_BYTES) {
        res.status(413).json({ detail: 'Upload exceeds 100 MB or has an invalid length' });
        return;
      }
    }

    if (activeWorkers >= MAX_CONCURRENT_JOBS) {
      res.status(429).json({ detail: 'Analysis queue is full' });
      return;
    }

    activeWorkers++;
    const jobId = randomBytes(16).toString('hex');
    const uploadPath = path.join(UPLOAD_DIR, `${jobId}.mp4`);
    let submitted = false;
    let totalBytes = 0;

    try {
      await new Promise<void>((resolve, reject) => {
        const stream = createWriteStream(uploadPath, { flags: 'wx', mode: 0o600 });
        let settled = false;

        const fail = (err: Error) => {
          if (settled) return;
          settled = true;
          stream.destroy();
          reject(err);
        };

        req.on('data', (chunk: Buffer) => {
          totalBytes += chunk.length;
          if (totalBytes > MAX_UPLOAD_BYTES) {
            fail(Object.assign(new Error('Upload exceeds 100 MB'), { statusCode: 413 }));
            return;
          }
          if (!stream.write(chunk)) {
            req.pause();
            stream.once('drain', () => req.resume());
          }
        });

        req.on('end', () => {
          stream.end();
        });

        req.on('error', (err) => fail(err));
        stream.on('error', (err) => fail(err));
        stream.on('finish', () => {
          if (!settled) {
            settled = true;
            resolve();
          }
        });
      });

      if (totalBytes === 0) {
        await unlink(uploadPath).catch(() => {});
        res.status(400).json({ detail: 'Upload is empty' });
        return;
      }

      JOBS.set(jobId, { status: 'queued' });
      submitted = true;
      void processJob(jobId, uploadPath);
      res.status(202).json({ job_id: jobId, status: 'queued' });
    } catch (err) {
      await unlink(uploadPath).catch(() => {});
      const statusCode =
        err && typeof err === 'object' && 'statusCode' in err && typeof err.statusCode === 'number'
          ? err.statusCode
          : 400;
      const message = err instanceof Error ? err.message : 'Upload failed';
      res.status(statusCode).json({ detail: message });
    } finally {
      if (!submitted) {
        activeWorkers = Math.max(0, activeWorkers - 1);
      }
    }
  });

  app.get('/api/jobs/:job_id', (req: Request, res: Response) => {
    const jobId = String(req.params.job_id ?? '');
    if (!isValidJobId(jobId)) {
      res.status(404).json({ detail: 'Job not found' });
      return;
    }
    const record = JOBS.get(jobId);
    if (!record) {
      res.status(404).json({ detail: 'Job not found' });
      return;
    }
    res.setHeader('Cache-Control', 'no-store');
    res.json(record);
  });

  app.delete('/api/jobs/:job_id', (req: Request, res: Response) => {
    const jobId = String(req.params.job_id ?? '');
    if (!isValidJobId(jobId)) {
      res.status(404).json({ detail: 'Job not found' });
      return;
    }
    const record = JOBS.get(jobId);
    if (!record) {
      res.status(404).json({ detail: 'Job not found' });
      return;
    }
    if (record.status === 'queued' || record.status === 'processing') {
      res.status(409).json({ detail: 'Wait for processing to finish before deleting the result' });
      return;
    }
    JOBS.delete(jobId);
    res.status(204).end();
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Sync Study server listening on http://0.0.0.0:${PORT}`);
  });
}

void createServer();
