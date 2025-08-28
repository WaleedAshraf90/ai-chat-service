
const chatDiv = document.getElementById('chat');
const metaDiv = document.getElementById('meta');
const sendBtn = document.getElementById('send');
const msgInput = document.getElementById('msg');
const sessionInput = document.getElementById('session');

function addMessage(text, who) {
  const el = document.createElement('div');
  el.className = 'msg ' + who;
  el.textContent = text;
  chatDiv.appendChild(el);
  chatDiv.scrollTop = chatDiv.scrollHeight;
}

function showMeta(meta) {
  metaDiv.innerHTML = '';
  const el = document.createElement('div');
  el.className = 'meta';
  el.textContent = `Latency: ${meta.latency_ms} ms | Provider: ${meta.provider} | Model: ${meta.model} | Tokens: in=${meta.usage.input_tokens} out=${meta.usage.output_tokens} total=${meta.usage.total_tokens}`;
  metaDiv.appendChild(el);
  if (meta.retrieved && meta.retrieved.length) {
    const pre = document.createElement('pre');
    pre.className = 'meta';
    pre.textContent = 'RAG snippets:\n' + meta.retrieved.map((r, i) => `#${i+1} Q: ${r.question}\nA: ${r.answer}`).join('\n\n');
    metaDiv.appendChild(pre);
  }
}

async function sendMessage() {
  const session_id = sessionInput.value.trim() || 'demo';
  const message = msgInput.value.trim();
  if (!message) return;
  addMessage(message, 'user');
  msgInput.value = '';
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({session_id, message})
    });
    const data = await res.json();
    addMessage(data.reply, 'assistant');
    showMeta(data);
  } catch (e) {
    addMessage('Error: ' + e.message, 'assistant');
  }
}

sendBtn.addEventListener('click', sendMessage);
msgInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') sendMessage();
});
