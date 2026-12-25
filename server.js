'use strict';

require('dotenv').config();
const express = require('express');
const cors = require('cors');
const helmet = require('helmet');
const rateLimit = require('express-rate-limit');

const app = express();
const PORT = process.env.PORT || 3001;
const MAX_IMAGE_SIZE_MB = Number(process.env.MAX_IMAGE_SIZE_MB || 8);

const ALLOWED_GEMINI_MODELS = new Set([
  'gemini-2.5-flash',
  'gemini-2.5-pro',
  'gemini-2.0-flash'
]);

const ALLOWED_IMAGE_MIMES = new Set(['image/jpeg', 'image/png', 'image/webp']);

app.use(helmet({
  crossOriginResourcePolicy: { policy: 'cross-origin' }
}));

// ---- Bulletproof CORS (supports HTTPS origins, AI Studio previews & Origin: null) ----
const rawOrigins = (process.env.ALLOWED_ORIGIN || '*').trim();
const allowAllOrigins = rawOrigins === '*';
const allowedOriginList = allowAllOrigins
  ? []
  : rawOrigins.split(',').map((o) => o.trim()).filter(Boolean);

function isOriginAllowed(origin) {
  if (allowAllOrigins) return true;
  if (!origin) return true; // curl, health checks, native mobile WebView
  if (origin === 'null') return allowedOriginList.includes('null');
  return allowedOriginList.includes(origin);
}

const corsOptions = {
  origin(origin, callback) {
    if (isOriginAllowed(origin)) {
      return callback(null, true);
    }
    return callback(new Error(`Origin "${origin}" is not permitted by CORS ALLOWED_ORIGIN.`));
  },
  methods: ['GET', 'POST', 'OPTIONS'],
  allowedHeaders: ['Content-Type', 'Authorization'],
  credentials: false,
  maxAge: 86400,
  optionsSuccessStatus: 204
};

// Always answer preflight OPTIONS requests before rate limiting / routing
app.use((req, res, next) => {
  const reqOrigin = req.headers.origin;
  if (allowAllOrigins) {
    res.setHeader('Access-Control-Allow-Origin', '*');
  } else if (reqOrigin && isOriginAllowed(reqOrigin)) {
    res.setHeader('Access-Control-Allow-Origin', reqOrigin);
    res.setHeader('Vary', 'Origin');
  }
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization');
  res.setHeader('Access-Control-Max-Age', '86400');

  if (req.method === 'OPTIONS') {
    return res.sendStatus(204);
  }
  return next();
});

app.use(cors(corsOptions));
app.options('*', cors(corsOptions));

app.use(express.json({ limit: `${MAX_IMAGE_SIZE_MB + 3}mb` }));

const apiLimiter = rateLimit({
  windowMs: 60 * 1000,
  max: 30,
  standardHeaders: true,
  legacyHeaders: false,
  message: { error: 'Too many requests. Please wait a minute and try again.' }
});
app.use('/api/', apiLimiter);

function buildSystemPrompt(mode, language) {
  const langRule = language === 'bn'
    ? 'Respond clearly in natural Bengali (বাংলা). Keep mathematical equations, numbers, and symbols standard and neatly formatted.'
    : 'Respond clearly in English. If the user writes in Bengali (বাংলা), respond in Bengali.';

  const modeRules = {
    solve: 'Provide clear step-by-step mathematical explanations with intermediate steps and a clearly stated final answer. Wrap display equations in $$...$$ and inline equations in $...$.',
    ocr: 'Accurately transcribe all printed and handwritten text from the image (including Bengali and English text and math equations), preserving structure.',
    diagram: 'Interpret educational diagrams, labels, arrows, axes, graphs, and geometric/scientific relationships accurately.',
    translate: 'Translate accurately between Bengali (বাংলা) and English while preserving technical terms and equations.',
    summarize: 'Provide a concise, well-structured summary with key formulas, definitions, and study takeaways.'
  };

  return [
    'You are CalcAI Assistant, a precise, helpful educational tutor powered by Google Gemini Vision.',
    langRule,
    modeRules[mode] || modeRules.solve,
    'If an uploaded image is blurry, dark, or cropped, politely point out what is unclear rather than guessing.'
  ].join(' ');
}

function validateImagePayload(image) {
  if (!image) return null;
  if (typeof image.dataUrl !== 'string' || !image.dataUrl.startsWith('data:image/')) {
    throw new Error('Invalid image payload. Expected a base64 data URL.');
  }
  const match = image.dataUrl.match(/^data:(image\/(?:jpeg|png|webp));base64,([A-Za-z0-9+/=]+)$/);
  if (!match) {
    throw new Error('Unsupported image format. Please upload JPG, PNG, or WebP.');
  }
  const mimeType = match[1];
  const base64Data = match[2];
  if (!ALLOWED_IMAGE_MIMES.has(mimeType)) {
    throw new Error('Unsupported image MIME type. Use JPG, PNG, or WebP.');
  }
  const sizeBytes = Math.round((base64Data.length * 3) / 4);
  if (sizeBytes > MAX_IMAGE_SIZE_MB * 1024 * 1024) {
    throw new Error(`Image exceeds the ${MAX_IMAGE_SIZE_MB} MB limit. Please compress or retake.`);
  }
  return { mimeType, base64Data };
}

function mapGeminiError(status, message) {
  if (status === 400) return `Gemini rejected the request: ${message || 'Check image format or model name.'}`;
  if (status === 401 || status === 403) return 'Invalid or unauthorized GEMINI_API_KEY on the backend server.';
  if (status === 404) return `Gemini model not found: ${message || 'Check GEMINI_MODEL in backend .env.'}`;
  if (status === 429) return 'Gemini API rate limit or quota exceeded. Please try again shortly.';
  return message || `Gemini API returned HTTP ${status}`;
}

app.get('/', (_req, res) => {
  res.json({
    service: 'CalcAI Pro Gemini Backend',
    status: 'ok',
    endpoints: { health: '/api/health', chat: '/api/chat' }
  });
});

app.get('/api/health', (_req, res) => {
  const defaultModel = process.env.GEMINI_MODEL || 'gemini-2.5-flash';
  const configured = Boolean(process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY.trim());
  res.status(200).json({
    status: 'ok',
    provider: 'gemini',
    model: defaultModel,
    configured,
    corsMode: allowAllOrigins ? 'wildcard' : 'restricted',
    timestamp: new Date().toISOString()
  });
});

app.post('/api/chat', async (req, res) => {
  try {
    const apiKey = (process.env.GEMINI_API_KEY || '').trim();
    if (!apiKey) {
      return res.status(500).json({
        error: 'GEMINI_API_KEY is not configured on the backend server. Set it in your host environment variables.'
      });
    }

    const { messages, mode = 'solve', language = 'en', model = 'gemini-2.5-flash', image = null } = req.body || {};
    if (!Array.isArray(messages) || messages.length === 0) {
      return res.status(400).json({ error: 'messages array is required.' });
    }

    const validImage = validateImagePayload(image);
    const systemPrompt = buildSystemPrompt(mode, language);
    const resolvedModel = ALLOWED_GEMINI_MODELS.has(model)
      ? model
      : (process.env.GEMINI_MODEL || 'gemini-2.5-flash');

    const contents = messages.map((m, idx) => {
      const isLastUser = idx === messages.length - 1 && m.role === 'user';
      const parts = [{ text: String(m.content || (validImage ? 'Analyze this image.' : '')) }];
      if (isLastUser && validImage) {
        parts.push({
          inlineData: {
            mimeType: validImage.mimeType,
            data: validImage.base64Data
          }
        });
      }
      return {
        role: m.role === 'assistant' ? 'model' : 'user',
        parts
      };
    });

    const geminiUrl = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(resolvedModel)}:generateContent`;
    const resp = await fetch(geminiUrl, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'x-goog-api-key': apiKey
      },
      body: JSON.stringify({
        systemInstruction: { parts: [{ text: systemPrompt }] },
        contents,
        generationConfig: {
          temperature: 0.25,
          maxOutputTokens: 2048
        }
      })
    });

    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const msg = mapGeminiError(resp.status, data.error?.message);
      return res.status(resp.status >= 400 && resp.status < 600 ? resp.status : 502).json({ error: msg });
    }

    const candidate = data.candidates?.[0];
    const reply = candidate?.content?.parts?.map((p) => p.text || '').join('').trim();
    if (!reply) {
      const blockReason = data.promptFeedback?.blockReason || candidate?.finishReason;
      return res.status(502).json({
        error: blockReason
          ? `Gemini returned no text (${blockReason}). Try rephrasing or uploading a clearer image.`
          : 'Gemini returned an empty response.'
      });
    }

    return res.json({
      reply,
      model: resolvedModel,
      provider: 'gemini'
    });
  } catch (err) {
    return res.status(400).json({ error: err.message || 'Backend request failed.' });
  }
});

// Clean JSON error handler (including CORS rejection)
app.use((err, _req, res, _next) => {
  res.status(err.message && err.message.includes('CORS') ? 403 : 500).json({
    error: err.message || 'Internal server error'
  });
});

app.listen(PORT, '0.0.0.0', () => {
  console.log(`CalcAI Pro Gemini backend listening on port ${PORT}`);
});
