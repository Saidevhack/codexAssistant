/**
 * Local WhatsApp Streamable HTTP MCP Server for Ornith V2 Desktop.
 * Exposes WhatsApp messaging and chat history as Streamable HTTP MCP tools (protocol 2024-11-05).
 */
const http = require('http');
const path = require('path');
const fs = require('fs');
const os = require('os');

let baileys = null;
let qrcode = null;
let pino = null;

try {
  baileys = require('@whiskeysockets/baileys');
  qrcode = require('qrcode-terminal');
  pino = require('pino');
} catch (e) {
  // Dependencies still installing or loaded asynchronously
}

const PORT = parseInt(process.argv[2] || process.env.ORNITH_WHATSAPP_PORT || '8766', 10);
const DEFAULT_AUTH_DIR = path.join(
  os.homedir(),
  '.personalAssistant',
  'v2-desktop-preview',
  'secrets',
  'whatsapp_auth'
);
const AUTH_DIR = process.env.WHATSAPP_AUTH_DIR || process.env.ORNITH_WHATSAPP_AUTH_DIR || DEFAULT_AUTH_DIR;
const MESSAGES_STORE_FILE = path.join(AUTH_DIR, 'messages_store.json');
const CHATS_STORE_FILE = path.join(AUTH_DIR, 'chats_store.json');

// In-memory state
let sock = null;
let isConnected = false;
let currentQR = null;
let connectedUser = null;
const recentMessages = new Map(); // chatJid -> array of messages
const knownChats = new Map(); // chatJid -> { name, unreadCount, lastTimestamp }

function loadStoreFromDisk() {
  try {
    if (fs.existsSync(CHATS_STORE_FILE)) {
      const raw = fs.readFileSync(CHATS_STORE_FILE, 'utf-8');
      const data = JSON.parse(raw);
      for (const [jid, chat] of Object.entries(data)) {
        if (jid && chat) {
          knownChats.set(jid, chat);
        }
      }
      console.log(`[WhatsApp MCP] Loaded ${knownChats.size} chats from disk store`);
    }
  } catch (err) {
    console.error('[WhatsApp MCP] Failed to load chats store:', err.message);
  }

  try {
    if (fs.existsSync(MESSAGES_STORE_FILE)) {
      const raw = fs.readFileSync(MESSAGES_STORE_FILE, 'utf-8');
      const data = JSON.parse(raw);
      for (const [jid, msgs] of Object.entries(data)) {
        if (jid && Array.isArray(msgs)) {
          recentMessages.set(jid, msgs.slice(-50));
        }
      }
      console.log(`[WhatsApp MCP] Loaded message history for ${recentMessages.size} chats from disk store`);
    }
  } catch (err) {
    console.error('[WhatsApp MCP] Failed to load messages store:', err.message);
  }
}

let saveStoreTimeout = null;
function scheduleStoreSave() {
  if (saveStoreTimeout) return;
  saveStoreTimeout = setTimeout(() => {
    saveStoreTimeout = null;
    flushStoreToDisk();
  }, 1000);
}

function flushStoreToDisk() {
  try {
    if (!fs.existsSync(AUTH_DIR)) {
      fs.mkdirSync(AUTH_DIR, { recursive: true });
    }
    const chatsObj = {};
    for (const [jid, chat] of knownChats.entries()) {
      chatsObj[jid] = chat;
    }
    fs.writeFileSync(CHATS_STORE_FILE, JSON.stringify(chatsObj, null, 2), 'utf-8');

    const messagesObj = {};
    for (const [jid, msgs] of recentMessages.entries()) {
      if (Array.isArray(msgs) && msgs.length > 0) {
        messagesObj[jid] = msgs.slice(-50);
      }
    }
    fs.writeFileSync(MESSAGES_STORE_FILE, JSON.stringify(messagesObj, null, 2), 'utf-8');
  } catch (err) {
    console.error('[WhatsApp MCP] Failed to flush store to disk:', err.message);
  }
}

function extractTextFromMessage(msg) {
  if (!msg) return '';
  const rawMsg = msg.message || msg;
  const message = (baileys && baileys.normalizeMessageContent)
    ? baileys.normalizeMessageContent(rawMsg)
    : rawMsg;
  if (!message) return '';
  if (message.conversation) return message.conversation;
  if (message.extendedTextMessage?.text) return message.extendedTextMessage.text;
  if (message.imageMessage?.caption) return message.imageMessage.caption || '[Image]';
  if (message.videoMessage?.caption) return message.videoMessage.caption || '[Video]';
  if (message.documentMessage?.caption || message.documentMessage?.fileName) {
    return message.documentMessage.caption || `[Document: ${message.documentMessage.fileName || 'file'}]`;
  }
  if (message.reactionMessage?.text) return `[Reaction: ${message.reactionMessage.text}]`;
  if (message.pollCreationMessage?.name) return `[Poll: ${message.pollCreationMessage.name}]`;
  if (message.contactMessage?.displayName) return `[Contact: ${message.contactMessage.displayName}]`;
  if (message.locationMessage) return `[Location: ${message.locationMessage.name || 'Location'}]`;
  if (message.audioMessage) return '[Voice/Audio Message]';
  if (message.stickerMessage) return '[Sticker]';
  if (message.protocolMessage) return '';
  return '[Media or Special Message]';
}

function recordIncomingMessage(msg) {
  const jid = msg?.key?.remoteJid;
  if (!jid) return;
  const text = extractTextFromMessage(msg);
  if (!text) return;

  if (!recentMessages.has(jid)) {
    recentMessages.set(jid, []);
  }
  const list = recentMessages.get(jid);
  const msgId = msg.key?.id;

  const existingIdx = list.findIndex(m => m.id === msgId);
  const msgObj = {
    id: msgId,
    fromMe: Boolean(msg.key?.fromMe),
    sender: msg.key?.participant || (msg.key?.fromMe ? (sock?.user?.id || 'me') : jid),
    text,
    timestamp: Number(msg.messageTimestamp) || Math.floor(Date.now() / 1000)
  };

  if (existingIdx >= 0) {
    list[existingIdx] = msgObj;
  } else {
    list.push(msgObj);
    if (list.length > 50) list.shift();
  }

  const existingChat = knownChats.get(jid) || { jid };
  existingChat.lastMessage = text;
  existingChat.lastTimestamp = msgObj.timestamp || existingChat.lastTimestamp;
  if (msg.pushName && (!existingChat.name || existingChat.name === jid)) {
    existingChat.name = msg.pushName;
  }
  knownChats.set(jid, existingChat);
  scheduleStoreSave();
}

const TOOLS = [
  {
    name: 'whatsapp_get_status',
    title: 'Get WhatsApp Connection Status',
    description: 'Checks whether WhatsApp is currently connected, pairing, or disconnected, including user identity and pairing status.',
    inputSchema: {
      type: 'object',
      properties: {},
      required: []
    }
  },
  {
    name: 'whatsapp_list_chats',
    title: 'List WhatsApp Chats',
    description: 'Lists recent active conversations with contact/group names, JIDs, unread counts, and timestamps.',
    inputSchema: {
      type: 'object',
      properties: {
        limit: {
          type: 'integer',
          description: 'Maximum number of chats to return (default 15)',
          default: 15
        },
        unreadOnly: {
          type: 'boolean',
          description: 'If true, only return chats with unread messages',
          default: false
        }
      },
      required: []
    }
  },
  {
    name: 'whatsapp_get_chat_history',
    title: 'Get WhatsApp Chat History',
    description: 'Retrieves recent messages from a specific WhatsApp chat using its JID or contact phone number.',
    inputSchema: {
      type: 'object',
      properties: {
        chatJid: {
          type: 'string',
          description: 'The WhatsApp JID (e.g. 1234567890@s.whatsapp.net or group JID) or phone number'
        },
        limit: {
          type: 'integer',
          description: 'Number of recent messages to fetch (default 20)',
          default: 20
        }
      },
      required: ['chatJid']
    }
  },
  {
    name: 'whatsapp_search_contacts',
    title: 'Search WhatsApp Contacts and Chats',
    description: 'Searches known WhatsApp contacts and chat titles by name, phone number, or keyword.',
    inputSchema: {
      type: 'object',
      properties: {
        query: {
          type: 'string',
          description: 'Name or partial phone number to search'
        }
      },
      required: ['query']
    }
  },
  {
    name: 'whatsapp_send_message',
    title: 'Send WhatsApp Message',
    description: 'Sends a WhatsApp text message to an individual phone number or chat JID.',
    inputSchema: {
      type: 'object',
      properties: {
        recipient: {
          type: 'string',
          description: 'Phone number with country code (e.g. 15551234567) or chat JID (e.g. 15551234567@s.whatsapp.net)'
        },
        message: {
          type: 'string',
          description: 'The exact text message content to send'
        }
      },
      required: ['recipient', 'message']
    }
  }
];

function normalizeJid(raw) {
  let cleaned = String(raw).trim();
  if (cleaned.includes('@')) {
    return cleaned;
  }
  // Remove non-digit characters
  cleaned = cleaned.replace(/\D/g, '');
  // Auto-format 10-digit Indian numbers (starting with 6, 7, 8, or 9) to include country code 91
  if (cleaned.length === 10 && /^[6-9]/.test(cleaned)) {
    cleaned = `91${cleaned}`;
  }
  return `${cleaned}@s.whatsapp.net`;
}

async function initWhatsApp() {
  if (!baileys) {
    try {
      baileys = require('@whiskeysockets/baileys');
      qrcode = require('qrcode-terminal');
      pino = require('pino');
    } catch (e) {
      console.error('[WhatsApp MCP] Baileys dependencies not yet installed:', e.message);
      return;
    }
  }

  if (!fs.existsSync(AUTH_DIR)) {
    fs.mkdirSync(AUTH_DIR, { recursive: true });
  }

  const { state, saveCreds } = await baileys.useMultiFileAuthState(AUTH_DIR);
  const logger = pino ? pino({ level: 'silent' }) : undefined;
  const keyStore = baileys.makeCacheableSignalKeyStore
    ? baileys.makeCacheableSignalKeyStore(state.keys, logger)
    : state.keys;

  sock = baileys.default({
    auth: {
      creds: state.creds,
      keys: keyStore
    },
    printQRInTerminal: false,
    logger,
    browser: ['Personal Assistant', 'Chrome', '1.0.0'],
    syncFullHistory: true,
    markOnlineOnConnect: true,
    getMessage: async (key) => {
      const list = recentMessages.get(key.remoteJid) || [];
      const m = list.find(msg => msg.id === key.id);
      return m ? { conversation: m.text } : undefined;
    }
  });

  sock.ev.on('creds.update', saveCreds);

  sock.ev.on('connection.update', (update) => {
    const { connection, lastDisconnect, qr } = update;
    if (qr) {
      currentQR = qr;
      isConnected = false;
      try {
        console.log('\n================== WHATSAPP PAIRING QR CODE ==================');
        if (qrcode) {
          qrcode.generate(qr, { small: true });
        }
        console.log('Scan this QR code with WhatsApp on your phone (Settings > Linked Devices)');
        console.log('==============================================================\n');
      } catch (e) {
        // Suppress console write error if detached
      }
    }

    if (connection === 'open') {
      isConnected = true;
      currentQR = null;
      connectedUser = sock.user;
      console.log(`[WhatsApp MCP] Connected successfully as: ${sock.user?.id || 'User'}`);
      syncGroups().catch((e) => console.error('[WhatsApp MCP] Initial group sync error:', e.message));
    } else if (connection === 'close') {
      isConnected = false;
      const statusCode = lastDisconnect?.error?.output?.statusCode;
      const isLoggedOut = statusCode === baileys.DisconnectReason.loggedOut;
      const shouldReconnect = !isLoggedOut;
      console.log(`[WhatsApp MCP] Connection closed (status: ${statusCode}). Reconnecting: ${shouldReconnect}`);
      if (isLoggedOut) {
        console.log('[WhatsApp MCP] Session logged out (401). Clearing stale credentials to prompt fresh QR pairing...');
        try {
          fs.rmSync(AUTH_DIR, { recursive: true, force: true });
        } catch (e) {
          console.error('[WhatsApp MCP] Failed to clear stale auth dir:', e.message);
        }
        setTimeout(initWhatsApp, 1500);
      } else if (shouldReconnect) {
        setTimeout(initWhatsApp, 3000);
      }
    }
  });

  sock.ev.on('chats.set', ({ chats }) => {
    for (const c of chats || []) {
      if (!knownChats.has(c.id)) {
        knownChats.set(c.id, {
          jid: c.id,
          name: c.name || c.id,
          lastMessage: '',
          lastTimestamp: c.conversationTimestamp || 0
        });
      }
    }
    scheduleStoreSave();
  });

  sock.ev.on('contacts.upsert', (contacts) => {
    for (const contact of contacts || []) {
      const jid = contact.id;
      if (!jid) continue;
      const existing = knownChats.get(jid) || { jid };
      if (contact.notify || contact.verifiedName || contact.name) {
        existing.name = contact.notify || contact.verifiedName || contact.name;
      }
      knownChats.set(jid, existing);
    }
    scheduleStoreSave();
  });

  sock.ev.on('contacts.set', ({ contacts }) => {
    for (const contact of contacts || []) {
      const jid = contact.id;
      if (!jid) continue;
      const existing = knownChats.get(jid) || { jid };
      if (contact.notify || contact.verifiedName || contact.name) {
        existing.name = contact.notify || contact.verifiedName || contact.name;
      }
      knownChats.set(jid, existing);
    }
    scheduleStoreSave();
  });

  sock.ev.on('messaging-history.set', ({ chats, contacts, messages, isLatest }) => {
    console.log(`[WhatsApp MCP] Received history sync: ${chats?.length || 0} chats, ${contacts?.length || 0} contacts, ${messages?.length || 0} messages`);
    for (const contact of contacts || []) {
      if (!contact.id) continue;
      const existing = knownChats.get(contact.id) || { jid: contact.id };
      existing.name = contact.notify || contact.name || existing.name || contact.id;
      knownChats.set(contact.id, existing);
    }
    for (const chat of chats || []) {
      if (!chat.id) continue;
      const existing = knownChats.get(chat.id) || { jid: chat.id };
      if (chat.name) existing.name = chat.name;
      if (chat.conversationTimestamp) existing.lastTimestamp = chat.conversationTimestamp;
      knownChats.set(chat.id, existing);
    }
    for (const msg of messages || []) {
      recordIncomingMessage(msg);
    }
    scheduleStoreSave();
  });

  sock.ev.on('chats.upsert', (chats) => {
    for (const c of chats || []) {
      const existing = knownChats.get(c.id) || { jid: c.id };
      if (c.name) existing.name = c.name;
      knownChats.set(c.id, existing);
    }
    scheduleStoreSave();
  });

  sock.ev.on('groups.update', () => {
    syncGroups().catch(() => {});
  });

  sock.ev.on('messages.upsert', (m) => {
    if (!m.messages) return;
    for (const msg of m.messages) {
      recordIncomingMessage(msg);
    }
  });
}

let lastGroupSyncTime = 0;
async function syncGroups() {
  if (!sock || !isConnected) return;
  const now = Date.now();
  // Throttle to at most once every 60 seconds to avoid WhatsApp rate-overlimit errors
  if (now - lastGroupSyncTime < 60000) return;
  lastGroupSyncTime = now;
  try {
    const groups = await sock.groupFetchAllParticipating();
    for (const [jid, group] of Object.entries(groups || {})) {
      const existing = knownChats.get(jid) || { jid };
      existing.name = group.subject || existing.name || 'Group';
      existing.isGroup = true;
      existing.lastMessage = existing.lastMessage || '[Group Chat]';
      existing.lastTimestamp = existing.lastTimestamp || group.creation || Math.floor(Date.now() / 1000);
      knownChats.set(jid, existing);
    }
    scheduleStoreSave();
  } catch (err) {
    console.error('[WhatsApp MCP] Group sync error:', err.message);
  }
}

async function resolveRecipientJid(recipient) {
  const raw = String(recipient || '').trim();
  if (raw.includes('@')) {
    return raw;
  }
  // Pure digits or phone numbers
  if (/^\+?\d+$/.test(raw.replace(/\s+/g, ''))) {
    return normalizeJid(raw);
  }
  // Try finding group or contact by name
  if (sock && isConnected) {
    await syncGroups();
  }
  const needle = raw.toLowerCase();
  for (const [jid, chat] of knownChats.entries()) {
    if (chat.name && chat.name.toLowerCase() === needle) {
      return jid;
    }
  }
  for (const [jid, chat] of knownChats.entries()) {
    if (chat.name && chat.name.toLowerCase().includes(needle)) {
      return jid;
    }
  }
  return normalizeJid(raw);
}

// Tool handlers
async function handleToolCall(name, args) {
  switch (name) {
    case 'whatsapp_get_status': {
      if (sock && isConnected) {
        await syncGroups();
      }
      return {
        connected: isConnected,
        pairingRequired: !isConnected,
        user: connectedUser ? { id: connectedUser.id, name: connectedUser.name } : null,
        qrAvailable: Boolean(currentQR),
        authDirectory: AUTH_DIR,
        knownChatsCount: knownChats.size
      };
    }

    case 'whatsapp_list_chats': {
      if (sock && isConnected) {
        await syncGroups();
      }
      const limit = args.limit || 20;
      const chats = Array.from(knownChats.values())
        .sort((a, b) => (b.lastTimestamp || 0) - (a.lastTimestamp || 0))
        .slice(0, limit);
      return {
        chats,
        count: chats.length,
        totalTracked: knownChats.size,
        connected: isConnected
      };
    }

    case 'whatsapp_get_chat_history': {
      const jid = await resolveRecipientJid(args.chatJid);
      const limit = args.limit || 20;
      let history = recentMessages.get(jid) || [];
      if (history.length === 0) {
        const chatInfo = knownChats.get(jid);
        if (chatInfo && chatInfo.lastMessage && chatInfo.lastMessage !== '[Group Chat]') {
          history = [
            {
              id: 'last_known',
              fromMe: false,
              sender: chatInfo.name || jid,
              text: chatInfo.lastMessage,
              timestamp: chatInfo.lastTimestamp || Math.floor(Date.now() / 1000)
            }
          ];
        } else if (chatInfo && chatInfo.isGroup) {
          history = [
            {
              id: 'status_info',
              fromMe: false,
              sender: chatInfo.name || jid,
              text: `[Group "${chatInfo.name || 'Assistant'}" active; waiting for incoming message history]`,
              timestamp: chatInfo.lastTimestamp || Math.floor(Date.now() / 1000)
            }
          ];
        }
      }
      return {
        chatJid: jid,
        messages: history.slice(-limit),
        count: history.slice(-limit).length,
        connected: isConnected
      };
    }

    case 'whatsapp_search_contacts': {
      if (sock && isConnected) {
        await syncGroups();
      }
      const query = (args.query || '').toLowerCase();
      const results = [];
      for (const [jid, chat] of knownChats.entries()) {
        if (
          jid.toLowerCase().includes(query) ||
          (chat.name && chat.name.toLowerCase().includes(query))
        ) {
          results.push(chat);
        }
      }
      return {
        query,
        matches: results,
        count: results.length
      };
    }

    case 'whatsapp_send_message': {
      if (!isConnected || !sock) {
        throw new Error(
          'WhatsApp is not connected. Scan the pairing QR code first before sending messages.'
        );
      }
      const recipientJid = await resolveRecipientJid(args.recipient);
      const text = String(args.message || '');
      const sent = await sock.sendMessage(recipientJid, { text });
      
      // Store in RAM so subsequent whatsapp_get_chat_history calls immediately see this sent message
      if (!recentMessages.has(recipientJid)) {
        recentMessages.set(recipientJid, []);
      }
      const list = recentMessages.get(recipientJid);
      list.push({
        id: sent.key.id,
        fromMe: true,
        sender: sock.user?.id || 'me',
        text,
        timestamp: sent.messageTimestamp || Math.floor(Date.now() / 1000)
      });
      if (list.length > 50) list.shift();

      const existingChat = knownChats.get(recipientJid) || { jid: recipientJid };
      existingChat.lastMessage = text;
      existingChat.lastTimestamp = Math.floor(Date.now() / 1000);
      knownChats.set(recipientJid, existingChat);
      scheduleStoreSave();

      return {
        success: true,
        recipient: recipientJid,
        messageId: sent.key.id,
        timestamp: sent.messageTimestamp
      };
    }

    default:
      throw new Error(`Unknown WhatsApp tool: ${name}`);
  }
}

// HTTP Server
const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, `http://${req.headers.host}`);

  if (req.method === 'GET' && url.pathname === '/health') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(
      JSON.stringify({
        name: 'LocalWhatsAppMCP',
        status: isConnected ? 'ready' : 'pairing_required',
        connected: isConnected,
        qr: currentQR,
        user: connectedUser
      })
    );
    return;
  }

  if (req.method === 'POST' && url.pathname === '/mcp/v1') {
    let body = '';
    req.on('data', (chunk) => {
      body += chunk;
    });
    req.on('end', async () => {
      try {
        const payload = JSON.parse(body);
        const { jsonrpc, id, method, params } = payload;

        if (jsonrpc !== '2.0') {
          res.writeHead(400, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ jsonrpc: '2.0', id, error: { code: -32600, message: 'Invalid Request' } }));
          return;
        }

        if (method === 'initialize') {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              jsonrpc: '2.0',
              id,
              result: {
                protocolVersion: '2024-11-05',
                capabilities: { tools: { listChanged: true } },
                serverInfo: {
                  name: 'WhatsApp',
                  version: '1.0.0',
                  icons: [
                    {
                      src: 'https://upload.wikimedia.org/wikipedia/commons/6/6b/WhatsApp.svg',
                      mimeType: 'image/svg+xml'
                    }
                  ]
                }
              }
            })
          );
          return;
        }

        if (method === 'notifications/initialized') {
          res.writeHead(204);
          res.end();
          return;
        }

        if (method === 'tools/list') {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              jsonrpc: '2.0',
              id,
              result: { tools: TOOLS }
            })
          );
          return;
        }

        if (method === 'tools/call') {
          const toolName = params?.name;
          const toolArgs = params?.arguments || {};
          try {
            const resultData = await handleToolCall(toolName, toolArgs);
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(
              JSON.stringify({
                jsonrpc: '2.0',
                id,
                result: {
                  content: [{ type: 'text', text: JSON.stringify(resultData, null, 2) }],
                  isError: false
                }
              })
            );
          } catch (err) {
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(
              JSON.stringify({
                jsonrpc: '2.0',
                id,
                result: {
                  content: [{ type: 'text', text: `Error: ${err.message}` }],
                  isError: true
                }
              })
            );
          }
          return;
        }

        res.writeHead(404, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ jsonrpc: '2.0', id, error: { code: -32601, message: `Method not found: ${method}` } }));
      } catch (err) {
        res.writeHead(500, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ jsonrpc: '2.0', id: null, error: { code: -32603, message: err.message } }));
      }
    });
    return;
  }

  res.writeHead(404);
  res.end('Not Found');
});

process.on('uncaughtException', (err) => {
  if (err && err.code === 'EPIPE') return;
  console.error('[WhatsApp MCP] Uncaught exception:', err?.message || err);
});

process.on('unhandledRejection', (reason) => {
  console.error('[WhatsApp MCP] Unhandled rejection:', reason);
});

process.on('SIGINT', () => {
  flushStoreToDisk();
  process.exit(0);
});

process.on('SIGTERM', () => {
  flushStoreToDisk();
  process.exit(0);
});

process.on('beforeExit', () => {
  flushStoreToDisk();
});

loadStoreFromDisk();

server.listen(PORT, '127.0.0.1', () => {
  console.log(`[WhatsApp MCP] Server listening on http://127.0.0.1:${PORT}/mcp/v1`);
  initWhatsApp().catch((err) => {
    console.error('[WhatsApp MCP] Init error:', err);
  });
});

module.exports = { TOOLS, WHATSAPP_TOOLS: TOOLS };

