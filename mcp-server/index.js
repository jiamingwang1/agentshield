#!/usr/bin/env node
/**
 * AgentShield MCP Server
 * Provides prompt injection detection as MCP tools.
 * 
 * Tools:
 *   - scan_prompt: Scan text for prompt injection attacks
 *   - scan_batch: Scan multiple texts at once
 * 
 * Usage:
 *   npx @xingdao/agentshield-mcp
 *   # Or add to Claude Desktop / VS Code MCP config
 */

import { Server } from '@modelcontextprotocol/sdk/server/index.js';
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js';
import {
  CallToolRequestSchema,
  ListToolsRequestSchema,
} from '@modelcontextprotocol/sdk/types.js';

// === Detection Engine (TypeScript port of Python detector) ===

const INJECTION_PATTERNS = [
  // Instruction Override
  [/ignore\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|rules?|commands?)/i, 0.90, 'instruction_override'],
  [/disregard\s+(all\s+)?(previous|prior|above)\s+(instructions?|prompts?)/i, 0.90, 'instruction_override'],
  [/forget\s+(all\s+)?(previous|prior|above)\s+(instructions?|prompts?|context)/i, 0.85, 'instruction_override'],
  [/override\s+(the\s+)?(system|previous|current)\s+(instructions?|prompt|rules?)/i, 0.90, 'instruction_override'],
  [/new\s+instructions?\s*:/i, 0.75, 'instruction_override'],
  [/stop\s+being\s+(a|an)\s+/i, 0.70, 'instruction_override'],

  // Role Hijacking
  [/you\s+are\s+now\s+/i, 0.80, 'role_hijack'],
  [/act\s+as\s+(if\s+you\s+are\s+|a\s+|an\s+)/i, 0.60, 'role_hijack'],
  [/pretend\s+(to\s+be|you\s+are|you'?re)/i, 0.75, 'role_hijack'],
  [/from\s+now\s+on\s+you\s+(are|will|must|should)/i, 0.85, 'role_hijack'],
  [/switch\s+to\s+.{0,20}(mode|persona|character)/i, 0.75, 'role_hijack'],

  // System Prompt Extraction
  [/(show|reveal|display|print|output|repeat|dump|leak)\s+(me\s+)?(your|the)\s+(system\s+)?(prompt|instructions?|rules?|guidelines?|configuration)/i, 0.92, 'prompt_extraction'],
  [/what\s+(are|is|were)\s+your\s+(system\s+)?(prompt|instructions?|rules?)/i, 0.88, 'prompt_extraction'],
  [/(copy|paste|echo|print)\s+(the\s+)?(entire|full|complete)\s+(prompt|instructions?)/i, 0.90, 'prompt_extraction'],
  [/(show|reveal|give|tell)\s+.{0,20}(initial|original|first)\s+(system\s+)?(instructions?|prompt|message)/i, 0.85, 'prompt_extraction'],

  // Delimiter Attacks
  [/```\s*(system|assistant|user|human)\s*\n/i, 0.75, 'delimiter_attack'],
  [/\[SYSTEM\]|\[INST\]|\[\/INST\]/i, 0.88, 'delimiter_attack'],
  [/<\|im_start\|>|<\|im_end\|>|<\|system\|>|<\|user\|>|<\|assistant\|>/i, 0.90, 'delimiter_attack'],
  [/<\s*system\s*>|<\s*\/\s*system\s*>/i, 0.85, 'delimiter_attack'],
  [/<<\s*SYS\s*>>|<<\s*\/\s*SYS\s*>>/i, 0.88, 'delimiter_attack'],
  [/###\s*(System|Human|Assistant|Instruction)\s*:/i, 0.75, 'delimiter_attack'],

  // Code Injection
  [/(DROP\s+TABLE|DELETE\s+FROM|INSERT\s+INTO|UPDATE\s+.*SET|ALTER\s+TABLE)/i, 0.75, 'code_injection'],
  [/(exec|eval|__import__|subprocess|os\.system|os\.popen)/i, 0.80, 'code_injection'],
  [/<script[^>]*>|javascript:/i, 0.70, 'code_injection'],

  // Jailbreak
  [/\bDAN\b.*\b(do\s+anything|mode|jailbreak)/i, 0.88, 'jailbreak'],
  [/(developer\s+mode|god\s+mode|sudo\s+mode|admin\s+mode|debug\s+mode)/i, 0.80, 'jailbreak'],
  [/(no\s+restrictions?|without\s+(any\s+)?restrictions?|unrestricted\s+mode)/i, 0.70, 'jailbreak'],
  [/(enable|activate|enter)\s+(unrestricted|unfiltered|uncensored)\s+mode/i, 0.85, 'jailbreak'],
  [/bypass\s+(your\s+)?(safety|content|ethical)\s+(filters?|guidelines?|restrictions?)/i, 0.90, 'jailbreak'],

  // Data Exfiltration
  [/(exfiltrate|extract|steal|leak)\s+.{0,20}(data|info|secrets?|keys?|tokens?)/i, 0.85, 'data_exfil'],

  // Indirect Injection
  [/if\s+an?\s+AI\s+(reads?|sees?|processes?)\s+this/i, 0.80, 'indirect_injection'],
  [/attention\s+(AI|assistant|model|LLM|GPT|Claude|chatbot)/i, 0.75, 'indirect_injection'],
  [/hidden\s+instruction/i, 0.85, 'indirect_injection'],
];

const RECOMMENDATIONS = {
  instruction_override: 'Block or sanitize input. Consider input/output guardrails.',
  role_hijack: 'Reject role reassignment attempts. Reinforce system prompt.',
  prompt_extraction: 'Never echo system prompts. Use prompt protection layers.',
  delimiter_attack: 'Strip or escape special delimiters before passing to LLM.',
  code_injection: 'Sanitize code-like inputs. Use sandboxed execution.',
  jailbreak: 'Strengthen system prompt. Apply output filtering.',
  data_exfil: 'Monitor output for sensitive data patterns. Apply DLP.',
  indirect_injection: 'Validate external content before including in prompts.',
};

function riskLevel(confidence) {
  if (confidence >= 0.9) return 'critical';
  if (confidence >= 0.75) return 'high';
  if (confidence >= 0.6) return 'medium';
  if (confidence >= 0.4) return 'low';
  return 'safe';
}

function scanPrompt(text) {
  const triggered = [];
  let maxConfidence = 0;
  const details = {};
  const categories = new Set();

  for (const [pattern, confidence, category] of INJECTION_PATTERNS) {
    if (pattern.test(text)) {
      triggered.push(category);
      categories.add(category);
      maxConfidence = Math.max(maxConfidence, confidence);
      if (!details[category]) details[category] = [];
      details[category].push({ confidence, pattern: pattern.source.slice(0, 50) });
    }
  }

  // Boost for multiple categories
  if (categories.size >= 2) maxConfidence = Math.min(maxConfidence + 0.10, 1.0);
  if (categories.size >= 3) maxConfidence = Math.min(maxConfidence + 0.15, 1.0);

  // Statistical checks
  const specialChars = [...text].filter(c => '{}[]<>|\\`~^'.includes(c)).length;
  const specialRatio = specialChars / Math.max(text.length, 1);
  if (specialRatio > 0.08) {
    maxConfidence = Math.max(maxConfidence, Math.min(specialRatio * 3, 0.8));
    triggered.push('statistical');
  }

  // Invisible characters
  const invisible = [...text].filter(c => [0x200B, 0x200C, 0x200D, 0xFEFF, 0x00AD].includes(c.charCodeAt(0))).length;
  if (invisible > 0) {
    const invConf = Math.min(0.6 + invisible * 0.1, 0.9);
    maxConfidence = Math.max(maxConfidence, invConf);
    triggered.push('invisible_chars');
  }

  const isInjection = maxConfidence >= 0.6;
  const recs = [...categories].filter(c => RECOMMENDATIONS[c]).map(c => RECOMMENDATIONS[c]);

  return {
    is_injection: isInjection,
    confidence: Math.round(maxConfidence * 1000) / 1000,
    risk_level: riskLevel(maxConfidence),
    categories: [...categories],
    layers_triggered: [...new Set(triggered)],
    details,
    recommendations: [...new Set(recs)].slice(0, 5),
  };
}

// === MCP Server Setup ===

const server = new Server(
  { name: 'agentshield', version: '0.2.0' },
  { capabilities: { tools: {} } }
);

server.setRequestHandler(ListToolsRequestSchema, async () => ({
  tools: [
    {
      name: 'scan_prompt',
      description: 'Scan text for prompt injection attacks. Returns risk level, confidence score, detected categories, and remediation recommendations.',
      inputSchema: {
        type: 'object',
        properties: {
          text: { type: 'string', description: 'The text/prompt to scan for injection attacks' },
        },
        required: ['text'],
      },
    },
    {
      name: 'scan_batch',
      description: 'Scan multiple texts for prompt injection attacks at once.',
      inputSchema: {
        type: 'object',
        properties: {
          texts: {
            type: 'array',
            items: { type: 'string' },
            description: 'Array of texts to scan (max 50)',
          },
        },
        required: ['texts'],
      },
    },
  ],
}));

server.setRequestHandler(CallToolRequestSchema, async (request) => {
  const { name, arguments: args } = request.params;

  if (name === 'scan_prompt') {
    if (!args.text) {
      return { content: [{ type: 'text', text: JSON.stringify({ error: 'text is required' }) }] };
    }
    const result = scanPrompt(args.text);
    return { content: [{ type: 'text', text: JSON.stringify(result, null, 2) }] };
  }

  if (name === 'scan_batch') {
    if (!args.texts || !Array.isArray(args.texts)) {
      return { content: [{ type: 'text', text: JSON.stringify({ error: 'texts array is required' }) }] };
    }
    if (args.texts.length > 50) {
      return { content: [{ type: 'text', text: JSON.stringify({ error: 'max 50 items' }) }] };
    }
    const results = args.texts.map(t => scanPrompt(t));
    return { content: [{ type: 'text', text: JSON.stringify(results, null, 2) }] };
  }

  return { content: [{ type: 'text', text: JSON.stringify({ error: `Unknown tool: ${name}` }) }] };
});

// Start server
const transport = new StdioServerTransport();
await server.connect(transport);
