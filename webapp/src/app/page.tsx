"use client";

import {
  useCallback,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
} from "react";
import { FFmpeg } from "@ffmpeg/ffmpeg";
import { fetchFile } from "@ffmpeg/util";
import JSZip from "jszip";
import { saveAs } from "file-saver";

type TranscriptSegment = {
  start: number;
  end: number;
  text: string;
};

type EnergyPoint = {
  time: number;
  value: number;
};

type AudioEnergyAnalysis = {
  windowSize: number;
  values: number[];
  duration: number;
  maxValue: number;
  meanValue: number;
  points: EnergyPoint[];
};

type ClipProfile = {
  id: string;
  label: string;
  min: number;
  max: number;
  target: number;
};

type ClipCandidate = {
  id: string;
  label: string;
  start: number;
  end: number;
  duration: number;
  score: number;
  hookStrength: number;
  hookPreview: string;
  segments: TranscriptSegment[];
  text: string;
};

type Platform = "YouTube" | "Instagram" | "Facebook";

type PlatformPack = {
  captions: Record<"hook" | "emotional" | "curiosity", string>;
  description: string;
  hashtags: string[];
  keywords: string[];
};

type ClipResult = ClipCandidate & {
  videoBlob: Blob;
  videoUrl: string;
  platformContent: Record<Platform, PlatformPack>;
};

type AnalysisSummary = {
  duration: number;
  waveform: EnergyPoint[];
  transcript: TranscriptSegment[];
  keywords: string[];
  hooks: {
    time: number;
    score: number;
    preview: string;
  }[];
};

type StatusMessage = {
  label: string;
  detail?: string;
};

type WhisperChunk = {
  text?: string;
  timestamp?:
    | [number | null | undefined, number | null | undefined]
    | { start?: number | null; end?: number | null };
  start?: number | null;
  end?: number | null;
};

type WhisperResult = {
  chunks?: WhisperChunk[];
  segments?: WhisperChunk[];
  text?: string;
};

type WhisperPipeline = (
  audio: Float32Array,
  options: {
    chunk_length_s?: number;
    stride_length_s?: number;
    return_timestamps?: boolean;
  },
) => Promise<WhisperResult>;

const CLIP_PROFILES: ClipProfile[] = [
  { id: "short", label: "15–20 sec", min: 15, max: 20, target: 18 },
  { id: "medium", label: "30–40 sec", min: 30, max: 40, target: 35 },
  { id: "long", label: "50–60 sec", min: 50, max: 60, target: 55 },
];

const PLATFORMS: Platform[] = ["YouTube", "Instagram", "Facebook"];

const PLATFORM_CTA: Record<Platform, string> = {
  YouTube: "Subscribe for more storytelling breakdowns!",
  Instagram: "Follow & comment your take 👇",
  Facebook: "Follow and share this with a friend!",
};

const PLATFORM_BEST_TIMES: Record<Platform, string[]> = {
  YouTube: ["Tue 1:00 PM", "Wed 12:30 PM", "Thu 2:00 PM"],
  Instagram: ["Mon 9:30 AM", "Wed 11:00 AM", "Thu 10:30 AM"],
  Facebook: ["Tue 1:00 PM", "Thu 3:00 PM", "Fri 12:30 PM"],
};

const POSTING_CHECKLIST: string[] = [
  "Upload the exported 9:16 master file; double-check title safe margins.",
  "Use provided captions; pin the hook caption in the first comment where possible.",
  "Paste the SEO description and keywords; keep the first line as the hook.",
  "Apply the recommended hashtags for each platform.",
  "Enable HD uploads and auto-captions for accessibility.",
  "Schedule for the suggested time slot; monitor first 30 minutes for engagement.",
  "Respond to early comments with pinned prompts to boost retention.",
];

const STOP_WORDS = new Set([
  "the",
  "be",
  "to",
  "of",
  "and",
  "a",
  "in",
  "that",
  "have",
  "i",
  "it",
  "for",
  "not",
  "on",
  "with",
  "he",
  "as",
  "you",
  "do",
  "at",
  "this",
  "but",
  "his",
  "by",
  "from",
  "they",
  "we",
  "say",
  "her",
  "she",
  "or",
  "an",
  "will",
  "my",
  "one",
  "all",
  "would",
  "there",
  "their",
  "what",
  "so",
  "up",
  "out",
  "if",
  "about",
  "who",
  "get",
  "which",
  "go",
  "me",
  "when",
  "make",
  "can",
  "like",
  "time",
  "no",
  "just",
  "him",
  "know",
  "take",
  "into",
  "your",
  "good",
  "some",
  "could",
  "them",
  "see",
  "other",
  "than",
  "then",
  "now",
  "look",
  "only",
  "come",
  "its",
  "over",
  "think",
  "also",
  "back",
  "after",
  "use",
  "two",
  "how",
  "our",
  "work",
  "first",
  "well",
  "way",
  "even",
  "new",
  "want",
  "because",
  "any",
  "these",
  "give",
  "day",
  "most",
  "us",
]);

const CTA_EMOJIS = ["🔥", "🚀", "🎯", "🎬", "⚡️"];

function formatTime(seconds: number): string {
  const minutes = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60)
    .toString()
    .padStart(2, "0");
  const millis = Math.floor((seconds % 1) * 1000)
    .toString()
    .padStart(3, "0");
  return `${minutes}:${secs}.${millis}`;
}

function escapeDrawtext(text: string): string {
  return text
    .replace(/\\/g, "\\\\")
    .replace(/'/g, "\\'")
    .replace(/:/g, "\\:")
    .replace(/%/g, "\\%")
    .replace(/\[/g, "\\[")
    .replace(/\]/g, "\\]");
}

function wrapCaption(text: string, maxChars = 28): string {
  const words = text.split(/\s+/).filter(Boolean);
  const lines: string[] = [];
  let current = "";

  for (const word of words) {
    const candidate = current ? `${current} ${word}` : word;
    if (candidate.length > maxChars && current) {
      lines.push(current);
      current = word;
    } else {
      current = candidate;
    }
  }

  if (current) {
    lines.push(current);
  }

  return lines.slice(0, 3).join("\\n");
}

function mergeTranscriptSegments(
  segments: TranscriptSegment[],
  gapTolerance = 0.45,
): TranscriptSegment[] {
  if (segments.length === 0) {
    return [];
  }

  const merged: TranscriptSegment[] = [];
  let current = { ...segments[0] };

  for (let i = 1; i < segments.length; i += 1) {
    const segment = segments[i];
    if (segment.start - current.end <= gapTolerance) {
      current = {
        start: current.start,
        end: segment.end,
        text: `${current.text} ${segment.text}`.trim(),
      };
    } else {
      merged.push(current);
      current = { ...segment };
    }
  }

  merged.push(current);
  return merged;
}

function computeSpeechDensity(
  segments: TranscriptSegment[],
  start: number,
  end: number,
): number {
  const clipDuration = Math.max(end - start, 0.0001);
  let spoken = 0;

  for (const segment of segments) {
    const overlapStart = Math.max(segment.start, start);
    const overlapEnd = Math.min(segment.end, end);
    if (overlapEnd > overlapStart) {
      spoken += overlapEnd - overlapStart;
    }
  }

  return Math.min(spoken / clipDuration, 1);
}

function extractKeywords(text: string, limit = 12): string[] {
  const counts = new Map<string, number>();
  const words = text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .split(/\s+/)
    .filter(Boolean);

  for (const word of words) {
    if (STOP_WORDS.has(word) || word.length < 3) continue;
    counts.set(word, (counts.get(word) ?? 0) + 1);
  }

  return Array.from(counts.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, limit)
    .map(([word]) => word);
}

function buildHashtags(
  platform: Platform,
  keywords: string[],
  count: number,
): string[] {
  const base: Record<Platform, string[]> = {
    YouTube: ["#Shorts", "#YouTubeShorts", "#ViralMoments", "#CreatorTips"],
    Instagram: [
      "#Reels",
      "#ReelsInstagram",
      "#ViralReels",
      "#ContentCreator",
      "#BehindTheScenes",
    ],
    Facebook: ["#FacebookReels", "#Reels", "#ViralVideo", "#ContentHub"],
  };

  const topical = keywords
    .slice(0, Math.max(0, count - base[platform].length))
    .map((word) => `#${word.replace(/[^a-z0-9]/gi, "")}`);

  const combined = [...base[platform], ...topical].slice(0, count);
  return Array.from(new Set(combined));
}

function createCaptionVariants(
  clip: ClipCandidate,
  platform: Platform,
  keywords: string[],
): Record<"hook" | "emotional" | "curiosity", string> {
  const baseHook =
    clip.hookPreview ||
    clip.text.slice(0, 90) ||
    "This moment will change how you see it.";
  const keywordHighlight = keywords
    .slice(0, 2)
    .map((w) => w.toUpperCase())
    .join(" • ");
  const emoji = CTA_EMOJIS[Math.floor(Math.random() * CTA_EMOJIS.length)];

  const hook = `${emoji} ${baseHook} ${PLATFORM_CTA[platform]}`;
  const emotional = `This gave me chills: ${clip.text.slice(0, 120)} ${
    PLATFORM_CTA[platform]
  }`;
  const curiosity = `Can't believe what happens at ${formatTime(
    clip.start,
  )}… ${PLATFORM_CTA[platform]} ${
    keywordHighlight ? `| ${keywordHighlight}` : ""
  }`;

  return {
    hook,
    emotional,
    curiosity,
  };
}

function buildDescription(
  clip: ClipCandidate,
  platform: Platform,
  keywords: string[],
  hashtags: string[],
): string {
  const hookLine =
    clip.hookPreview.toUpperCase() || "DON'T MISS THIS MOMENT.";
  const keywordLine = keywords
    .slice(0, 6)
    .map((word) => `#${word}`)
    .join(" ");
  const context = `In this ${clip.label} cut we spotlight ${keywords
    .slice(0, 3)
    .join(", ")} with a rapid-fire hook and high-energy pacing.`;
  const cta = PLATFORM_CTA[platform];
  const tags = hashtags.join(" ");

  return [
    hookLine,
    "",
    context,
    "",
    `⏱️ Clip Range: ${formatTime(clip.start)} – ${formatTime(clip.end)}`,
    `🎙️ Hook Strength (first 2s): ${(clip.hookStrength * 100).toFixed(0)}%`,
    `📈 Virality Score: ${clip.score.toFixed(2)} / 1.00`,
    "",
    `${cta} ${keywordLine}`.trim(),
    "",
    tags,
  ].join("\n");
}

function pointsFromValues(
  values: number[],
  windowSize: number,
  maxValue: number,
): EnergyPoint[] {
  return values.map((value, index) => ({
    time: Number((index * windowSize).toFixed(2)),
    value: maxValue ? Number((value / maxValue).toFixed(3)) : 0,
  }));
}

function analyzeAudioEnergy(audioBuffer: AudioBuffer): AudioEnergyAnalysis {
  const sampleRate = audioBuffer.sampleRate;
  const raw = audioBuffer.getChannelData(0);
  const windowSize = 0.5;
  const windowSamples = Math.max(1, Math.floor(sampleRate * windowSize));
  const totalWindows = Math.ceil(raw.length / windowSamples);
  const values: number[] = [];
  let sum = 0;
  let maxValue = 0;

  for (let i = 0; i < totalWindows; i += 1) {
    let windowEnergy = 0;
    const start = i * windowSamples;
    const end = Math.min(start + windowSamples, raw.length);
    const len = end - start || 1;

    for (let j = start; j < end; j += 1) {
      const sample = raw[j];
      windowEnergy += sample * sample;
    }

    const rms = Math.sqrt(windowEnergy / len);
    values.push(rms);
    sum += rms;
    if (rms > maxValue) {
      maxValue = rms;
    }
  }

  const meanValue = sum / values.length || 0.0001;

  return {
    windowSize,
    values,
    duration: audioBuffer.duration,
    maxValue,
    meanValue,
    points: pointsFromValues(values, windowSize, maxValue),
  };
}

function getEnergyMetrics(
  energy: AudioEnergyAnalysis,
  start: number,
  end: number,
) {
  const { windowSize, values, maxValue } = energy;
  const startIndex = Math.max(Math.floor(start / windowSize), 0);
  const endIndex = Math.min(
    Math.ceil(end / windowSize),
    values.length - 1,
  );
  const hookEndIndex = Math.min(
    Math.ceil((start + 2) / windowSize),
    values.length - 1,
  );

  let sum = 0;
  let peak = 0;
  let count = 0;

  for (let i = startIndex; i <= endIndex; i += 1) {
    const value = values[i];
    sum += value;
    peak = Math.max(peak, value);
    count += 1;
  }

  let hookSum = 0;
  let hookCount = 0;
  for (let i = startIndex; i <= hookEndIndex; i += 1) {
    const value = values[i];
    hookSum += value;
    hookCount += 1;
  }

  const avg = count ? sum / count : 0;
  const hookAvg = hookCount ? hookSum / hookCount : 0;

  const normalize = (value: number) => (maxValue ? value / maxValue : 0);

  return {
    average: normalize(avg),
    peak: normalize(peak),
    hook: normalize(hookAvg),
  };
}

function createClipCandidate(
  profile: ClipProfile,
  energy: AudioEnergyAnalysis,
  transcript: TranscriptSegment[],
  keywords: string[],
): ClipCandidate | null {
  const candidates: ClipCandidate[] = [];
  const totalDuration = energy.duration;
  if (totalDuration < profile.min) {
    return null;
  }

  const step = Math.max(1, Math.round(profile.min / 6));

  for (let start = 0; start <= totalDuration - profile.min; start += step) {
    let end = start + profile.target;
    if (end > totalDuration) {
      end = totalDuration;
    }
    if (end - start < profile.min) continue;
    if (end - start > profile.max) {
      end = start + profile.max;
    }

    const metrics = getEnergyMetrics(energy, start, end);
    const speechDensity = computeSpeechDensity(transcript, start, end);
    const score =
      metrics.average * 0.45 +
      metrics.peak * 0.2 +
      metrics.hook * 0.2 +
      speechDensity * 0.15;

    const clipSegments = transcript.filter(
      (segment) => segment.end > start && segment.start < end,
    );
    const mergedSegments = mergeTranscriptSegments(clipSegments);
    const text = mergedSegments.map((segment) => segment.text).join(" ");

    const hookSegment = mergedSegments.find(
      (segment) => segment.start <= start + 2,
    );
    const fallbackHook = mergedSegments[0]?.text ?? "";
    const highlightKeyword = keywords.find((word) =>
      text.toLowerCase().includes(word.toLowerCase()),
    );
    const hookPreview = [hookSegment?.text, highlightKeyword]
      .filter(Boolean)
      .join(" — ");

    candidates.push({
      id: profile.id,
      label: profile.label,
      start,
      end,
      duration: end - start,
      score,
      hookStrength: metrics.hook,
      hookPreview: hookPreview || fallbackHook || "Instant hook moment.",
      segments: mergedSegments,
      text,
    });
  }

  if (!candidates.length) return null;

  candidates.sort((a, b) => b.score - a.score);
  return candidates[0];
}

function detectHookMoments(
  transcript: TranscriptSegment[],
  energy: AudioEnergyAnalysis,
): AnalysisSummary["hooks"] {
  const top: AnalysisSummary["hooks"] = [];

  for (const segment of transcript) {
    const metrics = getEnergyMetrics(energy, segment.start, segment.start + 2);
    const score =
      metrics.hook * 0.6 +
      metrics.peak * 0.25 +
      Math.min(segment.text.length / 80, 1) * 0.15;

    if (score < 0.3) continue;
    top.push({
      time: segment.start,
      score,
      preview: segment.text.trim(),
    });
  }

  return top
    .sort((a, b) => b.score - a.score)
    .slice(0, 5);
}

function buildFilterGraph(
  clip: ClipCandidate,
  relativeSegments: TranscriptSegment[],
): string {
  const baseFilters = [
    "scale=1080:-2:force_original_aspect_ratio=decrease",
    "pad=1080:1920:(1080-iw)/2:(1920-ih)/2",
  ];

  const captionFilters = relativeSegments
    .filter((segment) => segment.end - segment.start > 0.1)
    .map((segment) => {
    const localStart = Math.max(segment.start - clip.start, 0);
    const localEnd = Math.max(segment.end - clip.start, 0.001);
    const wrapped = wrapCaption(segment.text);
    const escaped = escapeDrawtext(wrapped);
    return [
      "drawtext=fontfile=fonts/Inter-Bold.ttf",
      `text='${escaped}'`,
      "fontcolor=0xFFFFFFFF",
      "fontsize=64",
      "line_spacing=16",
      "borderw=8",
      "bordercolor=0x000000dd",
      "box=1",
      "boxcolor=0x00000066",
      "boxborderw=32",
      "x=(w-text_w)/2",
      "y=h-260",
      `enable='between(t,${localStart.toFixed(2)},${localEnd.toFixed(2)})'`,
    ].join(":");
  });

  return [...baseFilters, ...captionFilters].join(",");
}

function generatePlatformContent(
  clip: ClipCandidate,
  keywords: string[],
): Record<Platform, PlatformPack> {
  const perPlatform: Record<Platform, PlatformPack> = {
    YouTube: {} as PlatformPack,
    Instagram: {} as PlatformPack,
    Facebook: {} as PlatformPack,
  };

  const enrichedKeywords =
    keywords.length > 0 ? keywords : extractKeywords(clip.text, 8);

  for (const platform of PLATFORMS) {
    const hashtags =
      platform === "Instagram"
        ? buildHashtags(platform, enrichedKeywords, 20)
        : platform === "YouTube"
          ? buildHashtags(platform, enrichedKeywords, 8)
          : buildHashtags(platform, enrichedKeywords, 8);

    const captions = createCaptionVariants(clip, platform, enrichedKeywords);
    const description = buildDescription(
      clip,
      platform,
      enrichedKeywords,
      hashtags,
    );

    perPlatform[platform] = {
      captions,
      description,
      hashtags,
      keywords: enrichedKeywords.slice(0, 10),
    };
  }

  return perPlatform;
}

export default function Home() {
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoUrl, setVideoUrl] = useState<string>("");
  const [status, setStatus] = useState<StatusMessage | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisSummary | null>(null);
  const [clips, setClips] = useState<ClipResult[]>([]);
  const [isProcessing, setIsProcessing] = useState(false);
  const [isExporting, setIsExporting] = useState(false);

  const ffmpegRef = useRef<FFmpeg | null>(null);
  const whisperRef = useRef<WhisperPipeline | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);

  const updateStatus = useCallback((label: string, detail?: string) => {
    setStatus({ label, detail });
  }, []);

  const ensureAudioContext = useCallback(() => {
    if (!audioContextRef.current) {
      audioContextRef.current = new AudioContext();
    }
    return audioContextRef.current;
  }, []);

  const ensureFFmpeg = useCallback(async () => {
    if (!ffmpegRef.current) {
      const instance = new FFmpeg();
      await instance.load({
        coreURL:
          "https://unpkg.com/@ffmpeg/core@0.12.6/dist/esm/ffmpeg-core.js",
      });
      ffmpegRef.current = instance;
    }

    const ffmpeg = ffmpegRef.current!;

    try {
      await ffmpeg.createDir("fonts");
    } catch {
      // directory already exists
    }

    try {
      await ffmpeg.readFile("fonts/Inter-Bold.ttf");
    } catch {
      const fontResponse = await fetch("/fonts/Inter-Bold.ttf");
      const fontBuffer = await fontResponse.arrayBuffer();
      await ffmpeg.writeFile("fonts/Inter-Bold.ttf", new Uint8Array(fontBuffer));
    }

    return ffmpeg;
  }, []);

  const ensureWhisper = useCallback(async () => {
    if (!whisperRef.current) {
      const { pipeline, env } = await import("@xenova/transformers");
      env.allowLocalModels = false;
      env.backends.onnx.wasm.wasmPaths =
        "https://cdn.jsdelivr.net/npm/@xenova/transformers@2.14.0/dist/wasm/";
      const pipelineInstance = (await pipeline(
        "automatic-speech-recognition",
        "Xenova/whisper-small.en",
        {
          quantized: true,
        },
      )) as WhisperPipeline;
      whisperRef.current = pipelineInstance;
    }
    return whisperRef.current;
  }, []);

  const resetState = useCallback(() => {
    setAnalysis(null);
    setClips([]);
    setError(null);
    setStatus(null);
  }, []);

  const handleFileChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => {
      const file = event.target.files?.[0];
      if (!file) return;
      setVideoFile(file);
      setVideoUrl(URL.createObjectURL(file));
      resetState();
    },
    [resetState],
  );

  const transcribeAudio = useCallback(
    async (
      audioBuffer: AudioBuffer,
    ): Promise<{ transcript: TranscriptSegment[]; text: string }> => {
      const whisper = await ensureWhisper();
      if (!whisper) {
        throw new Error("Failed to initialize speech model.");
      }
      const targetSampleRate = 16000;
      const offlineContext = new OfflineAudioContext(
        1,
        Math.ceil(audioBuffer.duration * targetSampleRate),
        targetSampleRate,
      );
      const bufferSource = offlineContext.createBufferSource();
      bufferSource.buffer = audioBuffer;
      bufferSource.connect(offlineContext.destination);
      bufferSource.start();
      const rendered = await offlineContext.startRendering();
      const channel = rendered.getChannelData(0);
      const transcriptResult = await whisper(channel, {
        chunk_length_s: 30,
        stride_length_s: 5,
        return_timestamps: true,
      });

      const rawChunks: WhisperChunk[] = Array.isArray(transcriptResult?.chunks)
        ? transcriptResult.chunks
        : Array.isArray(transcriptResult?.segments)
          ? transcriptResult.segments
          : [];

      const transcript: TranscriptSegment[] = rawChunks.map((chunk) => {
        const timestamp = chunk.timestamp ?? [chunk.start, chunk.end];
        const [startRaw, endRaw] = Array.isArray(timestamp)
          ? timestamp
          : [timestamp.start, timestamp.end];

        return {
          start: Number(startRaw ?? 0),
          end: Number(endRaw ?? 0),
          text: (chunk.text ?? "").trim(),
        };
      });

      const deduped = transcript.filter(
        (segment, index) =>
          segment.text &&
          (index === 0 ||
            segment.text !== transcript[index - 1]?.text ||
            segment.start !== transcript[index - 1]?.start),
      );

      const merged = mergeTranscriptSegments(deduped);

      return {
        transcript: merged,
        text: merged.map((segment) => segment.text).join(" "),
      };
    },
    [ensureWhisper],
  );

  const writeVideoToFFmpeg = useCallback(async (ffmpeg: FFmpeg, file: File) => {
    const fileName =
      "source-video" + (file.name.match(/\.[^.]+$/)?.[0] ?? ".mp4");
    try {
      await ffmpeg.deleteFile(fileName);
    } catch {
      // ignore
    }
    const data = await fetchFile(file);
    await ffmpeg.writeFile(fileName, data);
    return fileName;
  }, []);

  const extractAudioBuffer = useCallback(
    async (ffmpeg: FFmpeg, fileName: string) => {
      const audioName = "track.wav";
      try {
        await ffmpeg.deleteFile(audioName);
      } catch {
        // ignore
      }

      await ffmpeg.exec([
        "-i",
        fileName,
        "-ac",
        "1",
        "-ar",
        "16000",
        "-vn",
        audioName,
      ]);

      const audioData = (await ffmpeg.readFile(audioName)) as Uint8Array;
      const audioBufferBinary = audioData.buffer.slice(
        audioData.byteOffset,
        audioData.byteOffset + audioData.byteLength,
      );
      const audioContext = ensureAudioContext();
      const decoded = await audioContext.decodeAudioData(
        audioBufferBinary as ArrayBuffer,
      );
      return decoded;
    },
    [ensureAudioContext],
  );

  const generateClipVideo = useCallback(
    async (
      ffmpeg: FFmpeg,
      sourceName: string,
      clip: ClipCandidate,
      keywords: string[],
    ): Promise<ClipResult> => {
      const relativeSegments = clip.segments.map((segment) => ({
        start: Math.max(segment.start, clip.start),
        end: Math.min(segment.end, clip.end),
        text: segment.text,
      }));

      const filterGraph = buildFilterGraph(clip, relativeSegments);
      const outputName = `clip-${clip.id}.mp4`;

      try {
        await ffmpeg.deleteFile(outputName);
      } catch {
        // ignore
      }

      await ffmpeg.exec([
        "-ss",
        clip.start.toFixed(3),
        "-i",
        sourceName,
        "-t",
        clip.duration.toFixed(3),
        "-vf",
        filterGraph,
        "-af",
        "loudnorm=I=-16:TP=-1.5:LRA=11",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-movflags",
        "+faststart",
        outputName,
      ]);

      const videoData = (await ffmpeg.readFile(outputName)) as Uint8Array;
      const videoBuffer = videoData.buffer.slice(
        videoData.byteOffset,
        videoData.byteOffset + videoData.byteLength,
      ) as ArrayBuffer;
      const blob = new Blob([videoBuffer], { type: "video/mp4" });
      const url = URL.createObjectURL(blob);

      return {
        ...clip,
        videoBlob: blob,
        videoUrl: url,
        platformContent: generatePlatformContent(clip, keywords),
      };
    },
    [],
  );

  const handleProcess = useCallback(async () => {
    if (!videoFile || isProcessing) {
      return;
    }

    setIsProcessing(true);
    updateStatus("Initializing toolchain…");
    setError(null);

    try {
      const ffmpeg = await ensureFFmpeg();
      updateStatus("Loading video");
      const sourceName = await writeVideoToFFmpeg(ffmpeg, videoFile);

      updateStatus("Extracting audio & generating waveform");
      const audioBuffer = await extractAudioBuffer(ffmpeg, sourceName);
      const energy = analyzeAudioEnergy(audioBuffer);

      updateStatus("Transcribing speech with Whisper");
      const { transcript, text } = await transcribeAudio(audioBuffer);

      const keywords = extractKeywords(text, 14);
      const hooks = detectHookMoments(transcript, energy);

      const analysisSummary: AnalysisSummary = {
        duration: audioBuffer.duration,
        waveform: energy.points,
        transcript,
        keywords,
        hooks,
      };

      setAnalysis(analysisSummary);

      updateStatus("Selecting viral clip moments");
      const clipCandidates = CLIP_PROFILES.map((profile) =>
        createClipCandidate(profile, energy, transcript, keywords),
      ).filter(Boolean) as ClipCandidate[];

      updateStatus("Rendering clips with subtitles & loudness");
      const clipResults: ClipResult[] = [];
      for (const candidate of clipCandidates) {
        const clipResult = await generateClipVideo(
          ffmpeg,
          sourceName,
          candidate,
          keywords,
        );
        clipResults.push(clipResult);
      }

      setClips(clipResults);
      updateStatus("Done — assets ready for export");
    } catch (processingError: unknown) {
      console.error(processingError);
      setError(
        processingError instanceof Error
          ? processingError.message
          :
          "Processing failed. Please try a different video.",
      );
      setStatus(null);
    } finally {
      setIsProcessing(false);
    }
  }, [
    videoFile,
    isProcessing,
    ensureFFmpeg,
    writeVideoToFFmpeg,
    extractAudioBuffer,
    transcribeAudio,
    updateStatus,
    generateClipVideo,
  ]);

  const handleExport = useCallback(async () => {
    if (!clips.length || isExporting) return;
    setIsExporting(true);
    try {
      const zip = new JSZip();
      const buffers = await Promise.all(
        clips.map((clip) => clip.videoBlob.arrayBuffer()),
      );

      PLATFORMS.forEach((platform) => {
        const folder = zip.folder(platform);
        clips.forEach((clip, index) => {
          if (!folder) return;
          const slug = `${clip.id}-${Math.round(clip.duration)}s`.toLowerCase();
          folder.file(`${slug}.mp4`, buffers[index]);
          const captions = clip.platformContent[platform].captions;
          const description = clip.platformContent[platform].description;
          const hashtags = clip.platformContent[platform].hashtags.join(" ");
          const keywords = clip.platformContent[platform].keywords.join(", ");

          folder.file(
            `${slug}-captions.txt`,
            [
              "Hook:",
              captions.hook,
              "",
              "Emotional:",
              captions.emotional,
              "",
              "Curiosity:",
              captions.curiosity,
            ].join("\n"),
          );

          folder.file(`${slug}-description.txt`, description);
          folder.file(
            `${slug}-keywords.txt`,
            `Keywords: ${keywords}\nHashtags: ${hashtags}`,
          );
        });
      });

      zip.file(
        "posting-checklist.txt",
        POSTING_CHECKLIST.map((item, index) => `${index + 1}. ${item}`).join(
          "\n",
        ),
      );

      const blob = await zip.generateAsync({ type: "blob" });
      saveAs(blob, "agentic-clips-bundle.zip");
    } catch (exportError: unknown) {
      console.error(exportError);
      setError(
        exportError instanceof Error
          ? exportError.message
          : "Failed to export bundle.",
      );
    } finally {
      setIsExporting(false);
    }
  }, [clips, isExporting]);

  const waveformPath = useMemo(() => {
    if (!analysis?.waveform.length) return "";
    const width = 600;
    const height = 100;
    const { waveform } = analysis;
    return waveform
      .map((point, index) => {
        const x = (index / (waveform.length - 1 || 1)) * width;
        const y = height - point.value * height;
        return `${index === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
  }, [analysis]);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <main className="mx-auto flex w-full max-w-6xl flex-col gap-10 px-6 py-12">
        <header className="rounded-3xl border border-white/10 bg-white/5 p-8 shadow-[0_40px_120px_-50px_rgba(79,70,229,0.6)] backdrop-blur">
          <h1 className="text-3xl font-semibold tracking-tight">
            Agentic Video Automation Assistant
          </h1>
          <p className="mt-3 max-w-3xl text-slate-300">
            Upload a long-form video and generate viral-ready Shorts, Reels, and
            Clips with automated hook detection, transcripts, bold burned-in
            captions, and platform optimized metadata.
          </p>
        </header>

        <section className="grid gap-6 lg:grid-cols-[2fr,1fr]">
          <div className="rounded-3xl border border-white/10 bg-white/5 p-6">
            <h2 className="text-lg font-semibold">1. Upload Source Video</h2>
            <p className="mt-2 text-sm text-slate-300">
              Supported: MP4, MOV, WebM. Processing occurs locally in-browser.
            </p>

            <label className="mt-4 flex h-52 cursor-pointer flex-col items-center justify-center rounded-2xl border border-dashed border-indigo-400/60 bg-indigo-500/10 text-center text-indigo-100 transition hover:bg-indigo-500/20">
              <input
                type="file"
                accept="video/*"
                className="hidden"
                onChange={handleFileChange}
              />
              <span className="text-sm font-medium">
                {videoFile ? videoFile.name : "Drop or browse your video"}
              </span>
              <span className="mt-2 text-xs text-indigo-100/70">
                We never upload files — everything stays on your device.
              </span>
            </label>

            {videoUrl ? (
              <video
                className="mt-4 w-full rounded-2xl border border-white/10"
                controls
                src={videoUrl}
              />
            ) : null}

            <button
              onClick={handleProcess}
              disabled={!videoFile || isProcessing}
              className="mt-6 inline-flex items-center justify-center rounded-full bg-indigo-500 px-6 py-3 text-sm font-semibold text-white shadow-lg shadow-indigo-500/40 transition hover:bg-indigo-400 disabled:cursor-not-allowed disabled:bg-slate-600 disabled:shadow-none"
            >
              {isProcessing ? "Processing…" : "Analyze & Generate Clips"}
            </button>
            {status ? (
              <p className="mt-3 text-sm text-slate-300">
                {status.label}
                {status.detail ? ` — ${status.detail}` : ""}
              </p>
            ) : null}
            {error ? (
              <p className="mt-3 rounded-xl border border-red-400/20 bg-red-500/10 px-4 py-3 text-sm text-red-200">
                {error}
              </p>
            ) : null}
          </div>

          <aside className="flex flex-col gap-6">
            <div className="rounded-3xl border border-white/10 bg-white/5 p-6">
              <h3 className="text-base font-semibold">Posting Checklist</h3>
              <ul className="mt-3 space-y-2 text-sm text-slate-200">
                {POSTING_CHECKLIST.map((item, index) => (
                  <li key={item} className="flex gap-2">
                    <span className="mt-1 inline-flex h-5 w-5 items-center justify-center rounded-full bg-indigo-500/20 text-[10px] font-semibold text-indigo-200">
                      {index + 1}
                    </span>
                    <span>{item}</span>
                  </li>
                ))}
              </ul>
            </div>

            <div className="rounded-3xl border border-white/10 bg-white/5 p-6">
              <h3 className="text-base font-semibold">
                Best Posting Windows
              </h3>
              <ul className="mt-3 space-y-2 text-sm text-slate-200">
                {PLATFORMS.map((platform) => (
                  <li key={platform}>
                    <span className="font-medium text-indigo-200">
                      {platform}
                    </span>
                    <span className="ml-2 text-slate-300">
                      {PLATFORM_BEST_TIMES[platform].join(" • ")}
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          </aside>
        </section>

        {analysis ? (
          <section className="rounded-3xl border border-white/10 bg-white/5 p-8">
            <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
              <div>
                <h2 className="text-lg font-semibold">Analysis Overview</h2>
                <p className="text-sm text-slate-300">
                  Duration: {analysis.duration.toFixed(1)} s • Keywords:{" "}
                  {analysis.keywords.slice(0, 8).join(", ")}
                </p>
              </div>
              <div className="rounded-full bg-indigo-500/10 px-4 py-2 text-xs font-semibold text-indigo-200">
                Hook Hotspots: {analysis.hooks.length}
              </div>
            </div>

            {waveformPath ? (
              <div className="mt-6 rounded-2xl border border-indigo-500/30 bg-slate-950/60 p-4">
                <svg viewBox="0 0 600 100" className="h-24 w-full">
                  <path
                    d={waveformPath}
                    fill="none"
                    stroke="rgb(129 140 248)"
                    strokeWidth={2}
                    strokeLinecap="round"
                  />
                </svg>
                <p className="mt-2 text-xs text-slate-400">
                  Energy curve (normalized RMS). Peaks align with candidate hook
                  moments.
                </p>
              </div>
            ) : null}

            <div className="mt-6 grid gap-4 md:grid-cols-2 lg:grid-cols-3">
              {analysis.hooks.map((hook) => (
                <div
                  key={`${hook.time}-${hook.score}`}
                  className="rounded-2xl border border-indigo-500/20 bg-indigo-500/10 p-4"
                >
                  <p className="text-sm font-semibold text-indigo-100">
                    {formatTime(hook.time)} — Hook Score{" "}
                    {(hook.score * 100).toFixed(0)}%
                  </p>
                  <p className="mt-2 text-sm text-indigo-100/80">
                    {hook.preview}
                  </p>
                </div>
              ))}
            </div>
          </section>
        ) : null}

        {clips.length ? (
          <section className="space-y-8">
            <div className="flex items-center justify-between">
              <h2 className="text-lg font-semibold">Generated Clips</h2>
              <button
                onClick={handleExport}
                disabled={isExporting}
                className="inline-flex items-center justify-center rounded-full border border-indigo-400/40 bg-indigo-500/10 px-5 py-2 text-sm font-semibold text-indigo-100 transition hover:bg-indigo-500/20 disabled:cursor-not-allowed disabled:border-slate-500 disabled:text-slate-400"
              >
                {isExporting ? "Packaging…" : "Export Clips Bundle"}
              </button>
            </div>

            <div className="grid gap-6 lg:grid-cols-3">
              {clips.map((clip) => (
                <article
                  key={clip.id}
                  className="flex flex-col gap-4 rounded-3xl border border-white/10 bg-white/5 p-6"
                >
                  <div>
                    <h3 className="text-base font-semibold text-indigo-100">
                      {clip.label}
                    </h3>
                    <p className="text-xs text-slate-300">
                      {formatTime(clip.start)} – {formatTime(clip.end)} • Hook{" "}
                      {(clip.hookStrength * 100).toFixed(0)}% • Virality Score{" "}
                      {clip.score.toFixed(2)}
                    </p>
                  </div>

                  <video
                    className="w-full rounded-2xl border border-white/10"
                    controls
                    src={clip.videoUrl}
                  />

                  <div className="rounded-2xl border border-indigo-500/20 bg-indigo-500/10 p-4 text-sm text-indigo-100/90">
                    <p className="font-semibold uppercase tracking-wide text-indigo-200">
                      Hook Preview
                    </p>
                    <p className="mt-2 leading-relaxed">{clip.hookPreview}</p>
                  </div>

                  <details className="rounded-2xl border border-white/10 bg-white/5 p-4 text-sm text-slate-100/90">
                    <summary className="cursor-pointer select-none text-sm font-semibold text-indigo-100">
                      Transcript
                    </summary>
                    <div className="mt-3 space-y-2 text-xs leading-6 text-slate-200/80">
                      {clip.segments.map((segment) => (
                        <p key={`${segment.start}-${segment.end}`}>
                          <span className="font-semibold text-indigo-200">
                            {formatTime(segment.start)} –{" "}
                            {formatTime(segment.end)}
                          </span>{" "}
                          {segment.text}
                        </p>
                      ))}
                    </div>
                  </details>

                  <div className="space-y-3">
                    {PLATFORMS.map((platform) => (
                      <details
                        key={platform}
                        className="rounded-2xl border border-white/5 bg-slate-950/50 p-4 text-sm"
                      >
                        <summary className="cursor-pointer select-none text-indigo-100">
                          {platform} Assets
                        </summary>
                        <div className="mt-3 space-y-3 text-xs text-slate-200/90">
                          <div>
                            <p className="font-semibold text-indigo-200">
                              Captions
                            </p>
                            <ul className="mt-2 space-y-1">
                              {Object.entries(
                                clip.platformContent[platform].captions,
                              ).map(([style, caption]) => (
                                <li key={style}>
                                  <span className="font-semibold capitalize text-indigo-100">
                                    {style}:
                                  </span>{" "}
                                  {caption}
                                </li>
                              ))}
                            </ul>
                          </div>
                          <div>
                            <p className="font-semibold text-indigo-200">
                              Description
                            </p>
                            <pre className="mt-2 whitespace-pre-wrap rounded-xl border border-indigo-500/20 bg-indigo-500/10 p-3 text-[11px] leading-5 text-indigo-100/80">
                              {clip.platformContent[platform].description}
                            </pre>
                          </div>
                          <div className="flex flex-wrap gap-1">
                            {clip.platformContent[platform].hashtags.map(
                              (tag) => (
                                <span
                                  key={tag}
                                  className="rounded-full bg-indigo-500/10 px-3 py-1 text-[11px] font-medium text-indigo-100"
                                >
                                  {tag}
                                </span>
                              ),
                            )}
                          </div>
                        </div>
                      </details>
                    ))}
                  </div>
                </article>
              ))}
            </div>
          </section>
        ) : null}
      </main>
    </div>
  );
}
