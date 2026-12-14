<script setup>
import { computed, onMounted, ref, watch } from 'vue'
import { renderMarkdown } from '../utils/markdown'

const props = defineProps({
  message: {
    type: Object,
    required: true,
  },
})

const copied = ref(false)
const markdownRef = ref(null)

const COPY_ICON =
  '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>'

const CHECK_ICON =
  '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>'

const isAssistant = computed(() => props.message.role === 'assistant')

const renderedHtml = computed(() => {
  if (!isAssistant.value) return ''
  return renderMarkdown(props.message.content)
})

function formatTime(isoString) {
  if (!isoString) return ''
  return new Date(isoString).toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
  })
}

async function copyContent() {
  try {
    await navigator.clipboard.writeText(props.message.content || '')
    copied.value = true
    setTimeout(() => {
      copied.value = false
    }, 1500)
  } catch {
    copied.value = false
  }
}

function enhanceCodeBlocks() {
  const container = markdownRef.value
  if (!container) return

  const preBlocks = container.querySelectorAll('pre')
  preBlocks.forEach((pre) => {
    if (pre.parentElement?.classList.contains('code-block')) return

    const codeEl = pre.querySelector('code')
    const langMatch = codeEl?.className.match(/language-([\w-]+)/)
    const language = langMatch ? langMatch[1] : 'code'

    const wrapper = document.createElement('div')
    wrapper.className = 'code-block'

    const header = document.createElement('div')
    header.className = 'code-block-header'

    const langLabel = document.createElement('span')
    langLabel.className = 'code-lang'
    langLabel.textContent = language

    const copyBtn = document.createElement('button')
    copyBtn.type = 'button'
    copyBtn.className = 'code-copy-btn'
    copyBtn.title = 'Copy code'
    copyBtn.innerHTML = `${COPY_ICON}<span>Copy</span>`

    copyBtn.addEventListener('click', async () => {
      const codeText = codeEl ? codeEl.textContent || '' : pre.textContent || ''
      try {
        await navigator.clipboard.writeText(codeText)
        copyBtn.innerHTML = `${CHECK_ICON}<span>Copied</span>`
        copyBtn.classList.add('copied')
        setTimeout(() => {
          copyBtn.innerHTML = `${COPY_ICON}<span>Copy</span>`
          copyBtn.classList.remove('copied')
        }, 1500)
      } catch {
        // Ignore clipboard errors if browser denies permission
      }
    })

    header.appendChild(langLabel)
    header.appendChild(copyBtn)
    pre.parentNode.insertBefore(wrapper, pre)
    wrapper.appendChild(header)
    wrapper.appendChild(pre)
  })
}

onMounted(enhanceCodeBlocks)
watch(renderedHtml, enhanceCodeBlocks, { flush: 'post' })
</script>

<template>
  <article class="message-row" :class="message.role">
    <div v-if="!isAssistant" class="user-bubble">
      <p class="user-text">{{ message.content }}</p>
      <span class="user-time">{{ formatTime(message.createdAt) }}</span>
    </div>

    <div v-else class="assistant-card">
      <header class="card-header">
        <div class="card-identity">
          <span class="status-dot" aria-hidden="true" />
          <span class="role-label">
            Gemini<template v-if="message.memoryStrategy"> &middot; {{ message.memoryStrategy }}</template>
          </span>
        </div>
        <span class="timestamp">{{ formatTime(message.createdAt) }}</span>
      </header>

      <div ref="markdownRef" class="markdown-body" v-html="renderedHtml" />

      <footer class="card-footer">
        <button
          type="button"
          class="footer-action"
          :title="copied ? 'Copied' : 'Copy reply'"
          @click="copyContent"
        >
          <span class="material-symbols-outlined action-icon" aria-hidden="true">
            {{ copied ? 'check' : 'content_copy' }}
          </span>
          <span>{{ copied ? 'Copied' : 'Copy' }}</span>
        </button>

        <div class="footer-pills">
          <span v-if="message.model" class="meta-pill">{{ message.model }}</span>
          <span v-if="message.usage?.total_tokens" class="meta-pill">
            {{ message.usage.total_tokens }} tokens
          </span>
        </div>
      </footer>
    </div>
  </article>
</template>

<style scoped>
.message-row {
  display: flex;
  width: 100%;
}

.message-row.user {
  justify-content: flex-end;
}

.message-row.assistant {
  justify-content: flex-start;
}

.user-bubble {
  max-width: min(560px, 85%);
  padding: 1rem 1.35rem;
  border-radius: 20px 4px 20px 20px;
  background: var(--user-bubble-bg);
  color: var(--user-bubble-text);
}

.user-text {
  font-size: 0.98rem;
  line-height: 1.6;
  white-space: pre-wrap;
  word-break: break-word;
}

.user-time {
  display: block;
  text-align: right;
  font-family: var(--font-mono);
  font-size: 0.7rem;
  opacity: 0.8;
  margin-top: 0.35rem;
}

.assistant-card {
  width: 100%;
  max-width: 680px;
  padding: 1.25rem 1.4rem;
  border-radius: 4px 20px 20px 20px;
  background: var(--surface-low);
  border: 1px solid var(--outline-variant);
  color: var(--on-surface);
  transition: background-color 120ms ease-out, border-color 120ms ease-out;
}

.card-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  margin-bottom: 0.6rem;
}

.card-identity {
  display: flex;
  align-items: center;
  gap: 0.5rem;
}

.status-dot {
  width: 9px;
  height: 9px;
  border-radius: 999px;
  background: var(--secondary);
}

.role-label {
  font-size: 0.78rem;
  font-weight: 600;
  color: var(--secondary);
}

.timestamp {
  font-family: var(--font-mono);
  font-size: 0.75rem;
  color: var(--on-surface-variant);
  font-variant-numeric: tabular-nums;
}

.markdown-body {
  color: var(--on-surface);
  font-size: 0.96rem;
  line-height: 1.65;
  word-break: break-word;
}

.markdown-body :deep(p) {
  margin-bottom: 0.65rem;
}

.markdown-body :deep(p:last-child) {
  margin-bottom: 0;
}

.markdown-body :deep(strong) {
  font-weight: 600;
  color: var(--on-surface);
}

.markdown-body :deep(em) {
  font-style: italic;
}

.markdown-body :deep(h1),
.markdown-body :deep(h2),
.markdown-body :deep(h3) {
  font-family: var(--font-display);
  font-weight: 700;
  margin: 0.9rem 0 0.4rem;
  line-height: 1.3;
}

.markdown-body :deep(h1) {
  font-size: 1.2rem;
}

.markdown-body :deep(h2) {
  font-size: 1.08rem;
}

.markdown-body :deep(h3) {
  font-size: 0.98rem;
}

.markdown-body :deep(ul),
.markdown-body :deep(ol) {
  padding-left: 1.35rem;
  margin-bottom: 0.65rem;
}

.markdown-body :deep(li) {
  margin-bottom: 0.25rem;
}

.markdown-body :deep(code) {
  font-family: var(--font-mono);
  font-size: 0.85em;
  background: var(--surface-container);
  color: var(--on-surface);
  padding: 0.12rem 0.38rem;
  border-radius: 5px;
}

.markdown-body :deep(.code-block) {
  background: var(--code-bg);
  border-radius: 12px;
  overflow: hidden;
  margin: 0.75rem 0;
  border: 1px solid var(--outline-variant);
}

.markdown-body :deep(.code-block-header) {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0.42rem 0.8rem;
  background: var(--code-header-bg);
  color: #c5c5d3;
  font-size: 0.74rem;
}

.markdown-body :deep(.code-lang) {
  font-family: var(--font-mono);
  text-transform: lowercase;
}

.markdown-body :deep(.code-copy-btn) {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  background: transparent;
  color: #e1e2e5;
  border: 1px solid #444651;
  border-radius: 999px;
  padding: 0.16rem 0.55rem;
  font-size: 0.72rem;
  cursor: pointer;
}

.markdown-body :deep(.code-copy-btn:hover) {
  background: #282a2d;
}

.markdown-body :deep(.code-copy-btn.copied) {
  color: #87d3d6;
  border-color: #87d3d6;
}

.markdown-body :deep(pre) {
  background: var(--code-bg);
  color: var(--code-text);
  padding: 0.9rem 1rem;
  overflow-x: auto;
  margin: 0;
}

.markdown-body :deep(pre code) {
  background: transparent;
  color: inherit;
  padding: 0;
  font-size: 0.84rem;
}

.markdown-body :deep(blockquote) {
  border-left: 3px solid var(--brand-champagne);
  padding-left: 0.85rem;
  color: var(--on-surface-variant);
  margin: 0.65rem 0;
}

.markdown-body :deep(a) {
  color: var(--secondary);
  text-decoration: underline;
}

.card-footer {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin-top: 0.85rem;
  padding-top: 0.6rem;
  border-top: 1px solid var(--outline-variant);
}

.footer-action {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  padding: 0.25rem 0.6rem;
  border-radius: 999px;
  border: none;
  background: transparent;
  color: var(--on-surface-variant);
  font-family: var(--font-body);
  font-size: 0.76rem;
  font-weight: 500;
  cursor: pointer;
  transition: background-color 100ms ease-out;
}

.footer-action:hover {
  background: var(--surface-high);
  color: var(--on-surface);
}

.action-icon {
  font-size: 16px;
}

.footer-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
}

.meta-pill {
  font-family: var(--font-mono);
  font-size: 0.7rem;
  padding: 0.14rem 0.55rem;
  border-radius: 999px;
  background: var(--surface-container);
  color: var(--on-surface-variant);
}
</style>
