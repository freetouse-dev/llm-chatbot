<script setup>
import { computed, nextTick, onMounted, ref } from 'vue'
import ChatMessage from '../components/ChatMessage.vue'
import ConversationSidebar from '../components/ConversationSidebar.vue'
import StrategySelect from '../components/StrategySelect.vue'
import {
  checkDbHealth,
  clearConversationMemory,
  clearLongTermMemories,
  createConversation,
  createLongTermMemory,
  deleteConversation,
  deleteLongTermMemory,
  getConversation,
  getConversationEntities,
  getConversationEpisodes,
  getConversationSemanticMemories,
  getConversationSummary,
  getLongTermMemories,
  listConversations,
  sendChatMessage,
  updateConversation,
  updateLongTermMemory,
} from '../services/api'

const conversations = ref([])
const activeConversationId = ref(null)
const messages = ref([])
const draft = ref('')
const isLoading = ref(false)
const error = ref(null)
const dbStatus = ref('Checking DB...')
const dbReady = ref(false)
const messagesContainer = ref(null)
const chatInput = ref(null)

const isDark = ref(false)
const showSidebar = ref(true)
const activeUserId = ref('default_user')
const memoryStrategy = ref('buffer')
const windowSize = ref(4)
const longTermEnabled = ref(false)
const showInspector = ref(false)
const lastMemoryDebug = ref(null)
const storedSummary = ref(null)
const storedEntities = ref([])
const storedSemantic = ref([])
const storedEpisodes = ref([])
const longTermMemories = ref([])
const newLongTermFact = ref('')
const newLongTermCategory = ref('preference')

const userOptions = [
  { value: 'default_user', label: 'default_user', hint: 'Primary learner workspace' },
  { value: 'alice', label: 'alice', hint: 'Isolated test user A' },
  { value: 'bob', label: 'bob', hint: 'Isolated test user B' },
]

const userInitials = computed(() => {
  const cleaned = activeUserId.value.replace(/[^a-zA-Z0-9]/g, '').toUpperCase()
  return (cleaned.slice(0, 2) || 'LM')
})

const starterPrompts = [
  'I prefer dark mode and PostgreSQL for backend storage.',
  'Alice is a Python developer leading Project Orion.',
  'Which database fits my backend stack?',
]

const strategyOptions = [
  { value: 'buffer', label: 'Buffer', hint: 'Send full conversation history' },
  { value: 'window', label: 'Window', hint: 'Keep latest N messages only' },
  { value: 'summary', label: 'Summary', hint: 'Compress older turns into summary' },
  { value: 'summary_buffer', label: 'Summary Buffer', hint: 'Summary + latest N raw messages' },
  { value: 'entity', label: 'Entity', hint: 'Track people, projects & tools' },
  { value: 'semantic', label: 'Semantic', hint: 'pgvector similarity fact retrieval' },
  { value: 'episodic', label: 'Episodic', hint: 'Remember past events & outcomes' },
  { value: 'none', label: 'None', hint: 'Stateless single-turn mode' },
]

function adjustWindowSize(delta) {
  const next = Math.max(1, Math.min(100, (Number(windowSize.value) || 4) + delta))
  if (next !== windowSize.value) {
    windowSize.value = next
    handleSettingsChange()
  }
}

function applyTheme(dark) {
  isDark.value = dark
  document.documentElement.classList.toggle('dark', dark)
  localStorage.setItem('chatbot_theme', dark ? 'dark' : 'light')
}

function toggleTheme() {
  applyTheme(!isDark.value)
}

async function loadStatus() {
  try {
    const info = await checkDbHealth()
    dbStatus.value = `PostgreSQL + pgvector ${info.pgvector_version}`
    dbReady.value = true
  } catch {
    dbStatus.value = 'DB Disconnected'
    dbReady.value = false
  }
}

async function scrollToBottom() {
  await nextTick()
  if (messagesContainer.value) {
    messagesContainer.value.scrollTop = messagesContainer.value.scrollHeight
  }
}

async function focusInput() {
  await nextTick()
  chatInput.value?.focus()
}

function mapStoredMessage(msg) {
  return {
    id: msg.id,
    role: msg.role,
    content: msg.content,
    usage: msg.token_count ? { total_tokens: msg.token_count } : null,
    createdAt: msg.created_at,
  }
}

async function refreshConversations() {
  conversations.value = await listConversations(activeUserId.value)
}

async function refreshLongTermMemories() {
  longTermMemories.value = await getLongTermMemories(activeUserId.value, true)
}

async function handleUserChange() {
  error.value = null
  activeConversationId.value = null
  messages.value = []
  storedSummary.value = null
  storedEntities.value = []
  storedSemantic.value = []
  storedEpisodes.value = []
  lastMemoryDebug.value = null
  try {
    await Promise.all([refreshConversations(), refreshLongTermMemories()])
    if (conversations.value.length > 0) {
      await selectConversation(conversations.value[0].id)
    } else {
      await focusInput()
    }
  } catch (err) {
    error.value = err.response?.data?.detail || err.message || 'Failed to switch user'
  }
}

async function selectConversation(conversationId) {
  if (!conversationId) return
  error.value = null
  try {
    const uid = activeUserId.value
    const [detail, summaryData, entitiesData, semanticData, episodesData] = await Promise.all([
      getConversation(conversationId, uid),
      getConversationSummary(conversationId, uid),
      getConversationEntities(conversationId, uid),
      getConversationSemanticMemories(conversationId, uid),
      getConversationEpisodes(conversationId, uid),
    ])
    activeConversationId.value = detail.id
    memoryStrategy.value = detail.memory_strategy || 'buffer'
    windowSize.value = detail.window_size || 4
    longTermEnabled.value = Boolean(detail.long_term_enabled)
    messages.value = (detail.messages || []).map(mapStoredMessage)
    storedSummary.value = summaryData
    storedEntities.value = entitiesData
    storedSemantic.value = semanticData
    storedEpisodes.value = episodesData
    lastMemoryDebug.value = null
    await scrollToBottom()
    await focusInput()
  } catch (err) {
    error.value = err.response?.data?.detail || err.message || 'Failed to load conversation'
  }
}

async function handleNewConversation() {
  error.value = null
  try {
    const created = await createConversation({
      user_id: activeUserId.value,
      memory_strategy: memoryStrategy.value,
      window_size: Number(windowSize.value) || 4,
      long_term_enabled: longTermEnabled.value,
    })
    await refreshConversations()
    activeConversationId.value = created.id
    messages.value = []
    storedSummary.value = null
    storedEntities.value = []
    storedSemantic.value = []
    storedEpisodes.value = []
    lastMemoryDebug.value = null
    await focusInput()
  } catch (err) {
    error.value = err.response?.data?.detail || err.message || 'Failed to create conversation'
  }
}

async function handleSettingsChange() {
  const safeWindow = Math.max(1, Math.min(100, Number(windowSize.value) || 4))
  windowSize.value = safeWindow
  if (!activeConversationId.value) return
  try {
    await updateConversation(
      activeConversationId.value,
      {
        memory_strategy: memoryStrategy.value,
        window_size: safeWindow,
        long_term_enabled: longTermEnabled.value,
      },
      activeUserId.value,
    )
    await refreshConversations()
  } catch (err) {
    error.value = err.response?.data?.detail || err.message || 'Failed to update settings'
  }
}

function toggleLongTerm() {
  longTermEnabled.value = !longTermEnabled.value
  handleSettingsChange()
}

async function handleClearThreadMemory() {
  if (!activeConversationId.value || isLoading.value) return
  error.value = null
  try {
    await clearConversationMemory(activeConversationId.value, activeUserId.value)
    storedSummary.value = null
    storedEntities.value = []
    storedSemantic.value = []
    storedEpisodes.value = []
    lastMemoryDebug.value = null
  } catch (err) {
    error.value = err.response?.data?.detail || err.message || 'Failed to clear thread memory'
  }
}

async function handleAddLongTermMemory() {
  const fact = newLongTermFact.value.trim()
  if (!fact) return
  error.value = null
  try {
    await createLongTermMemory({
      user_id: activeUserId.value,
      fact_text: fact,
      category: newLongTermCategory.value,
    })
    newLongTermFact.value = ''
    await refreshLongTermMemories()
  } catch (err) {
    error.value = err.response?.data?.detail || err.message || 'Failed to save long-term memory'
  }
}

async function handleToggleLongTermItem(mem) {
  error.value = null
  try {
    await updateLongTermMemory(
      mem.id,
      { is_active: !mem.is_active },
      activeUserId.value,
    )
    await refreshLongTermMemories()
  } catch (err) {
    error.value = err.response?.data?.detail || err.message || 'Failed to update memory'
  }
}

async function handleDeleteLongTermItem(memoryId) {
  error.value = null
  try {
    await deleteLongTermMemory(memoryId, activeUserId.value)
    await refreshLongTermMemories()
  } catch (err) {
    error.value = err.response?.data?.detail || err.message || 'Failed to delete memory'
  }
}

async function handleClearAllLongTerm() {
  error.value = null
  try {
    await clearLongTermMemories(activeUserId.value)
    await refreshLongTermMemories()
  } catch (err) {
    error.value = err.response?.data?.detail || err.message || 'Failed to clear long-term memories'
  }
}

async function handleDeleteConversation(conversationId) {
  error.value = null
  try {
    await deleteConversation(conversationId, activeUserId.value)
    await refreshConversations()
    if (activeConversationId.value === conversationId) {
      if (conversations.value.length > 0) {
        await selectConversation(conversations.value[0].id)
      } else {
        activeConversationId.value = null
        messages.value = []
        storedSummary.value = null
        storedEntities.value = []
        storedSemantic.value = []
        storedEpisodes.value = []
        lastMemoryDebug.value = null
      }
    }
  } catch (err) {
    error.value = err.response?.data?.detail || err.message || 'Failed to delete conversation'
  }
}

async function submitText(text) {
  const cleaned = text.trim()
  if (!cleaned || isLoading.value) return

  error.value = null
  isLoading.value = true

  try {
    if (!activeConversationId.value) {
      const created = await createConversation({
        user_id: activeUserId.value,
        memory_strategy: memoryStrategy.value,
        window_size: Number(windowSize.value) || 4,
        long_term_enabled: longTermEnabled.value,
      })
      activeConversationId.value = created.id
    }

    messages.value.push({
      id: crypto.randomUUID(),
      role: 'user',
      content: cleaned,
      createdAt: new Date().toISOString(),
    })
    draft.value = ''
    await scrollToBottom()

    const response = await sendChatMessage(cleaned, {
      conversationId: activeConversationId.value,
      userId: activeUserId.value,
      memoryStrategy: memoryStrategy.value,
      windowSize: windowSize.value,
      longTermEnabled: longTermEnabled.value,
    })
    lastMemoryDebug.value = response.memory_debug || null
    messages.value.push({
      id: crypto.randomUUID(),
      role: 'assistant',
      content: response.reply,
      model: response.model,
      memoryStrategy: response.memory_strategy,
      usage: response.usage,
      createdAt: new Date().toISOString(),
    })
    const uid = activeUserId.value
    await Promise.all([
      refreshConversations(),
      refreshLongTermMemories(),
      getConversationSummary(activeConversationId.value, uid).then((data) => {
        storedSummary.value = data
      }),
      getConversationEntities(activeConversationId.value, uid).then((data) => {
        storedEntities.value = data
      }),
      getConversationSemanticMemories(activeConversationId.value, uid).then((data) => {
        storedSemantic.value = data
      }),
      getConversationEpisodes(activeConversationId.value, uid).then((data) => {
        storedEpisodes.value = data
      }),
    ])
  } catch (err) {
    error.value = err.response?.data?.detail || err.message || 'Request failed'
  } finally {
    isLoading.value = false
    await scrollToBottom()
    await focusInput()
  }
}

function handleSend() {
  submitText(draft.value)
}

function handleKeydown(event) {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault()
    handleSend()
  }
}

onMounted(async () => {
  const savedTheme = localStorage.getItem('chatbot_theme')
  applyTheme(savedTheme === 'dark')

  await loadStatus()
  try {
    await Promise.all([refreshConversations(), refreshLongTermMemories()])
    if (conversations.value.length > 0) {
      await selectConversation(conversations.value[0].id)
    }
  } catch (err) {
    error.value = err.response?.data?.detail || err.message || 'Failed to load conversations'
  }
  await focusInput()
})
</script>

<template>
  <div class="app-shell">
    <!-- Left Vertical Tri-hue Icon Rail -->
    <aside class="icon-rail">
      <div class="rail-top">
        <div class="brand-mark" title="LLM Memory Studio">
          <span class="dot-royal" />
          <span class="dot-verdigris" />
          <span class="dot-champagne" />
        </div>

        <nav aria-label="Workspace controls" class="rail-nav">
          <button
            type="button"
            class="rail-btn"
            :class="{ active: showSidebar }"
            title="Toggle threads panel"
            aria-label="Toggle threads panel"
            @click="showSidebar = !showSidebar"
          >
            <span class="material-symbols-outlined" aria-hidden="true">forum</span>
          </button>

          <button
            type="button"
            class="rail-btn"
            :class="{ active: showInspector }"
            title="Toggle memory inspector"
            aria-label="Toggle memory inspector"
            @click="showInspector = !showInspector"
          >
            <span class="material-symbols-outlined" aria-hidden="true">psychology</span>
          </button>
        </nav>
      </div>

      <div class="rail-bottom">
        <button
          type="button"
          class="rail-round-btn"
          :title="isDark ? 'Switch to light theme' : 'Switch to dark theme'"
          aria-label="Toggle light and dark theme"
          @click="toggleTheme"
        >
          <span class="material-symbols-outlined" aria-hidden="true">
            {{ isDark ? 'light_mode' : 'dark_mode' }}
          </span>
        </button>

        <div class="user-badge" :title="`Active user: ${activeUserId}`">{{ userInitials }}</div>
      </div>
    </aside>

    <!-- Collapsible Thread List -->
    <ConversationSidebar
      v-if="showSidebar"
      :conversations="conversations"
      :active-id="activeConversationId"
      :loading="isLoading"
      @create="handleNewConversation"
      @select="selectConversation"
      @delete="handleDeleteConversation"
    />

    <!-- Main Editorial Chat Stage -->
    <div class="main-stage">
      <!-- Slim Top Header -->
      <header class="top-header">
        <div class="header-inner">
          <div class="header-title-group">
            <span class="header-title">Memory Studio</span>
            <span class="db-chip" :class="{ warn: !dbReady }">
              <span class="material-symbols-outlined chip-icon" aria-hidden="true">
                auto_awesome
              </span>
              <span>{{ dbStatus }}</span>
            </span>
          </div>

          <div class="header-actions">
            <button
              type="button"
              class="pill-btn"
              aria-label="Switch between light and dark theme"
              @click="toggleTheme"
            >
              <span class="material-symbols-outlined pill-icon accent-ochre" aria-hidden="true">
                {{ isDark ? 'light_mode' : 'dark_mode' }}
              </span>
              <span class="pill-label">{{ isDark ? 'Light theme' : 'Dark theme' }}</span>
            </button>

            <button
              type="button"
              class="pill-btn subtle"
              :disabled="isLoading"
              @click="handleNewConversation"
            >
              <span class="material-symbols-outlined pill-icon" aria-hidden="true">add</span>
              <span class="pill-label">New thread</span>
            </button>
          </div>
        </div>
      </header>

      <!-- Memory Strategy Controls Strip -->
      <section class="controls-strip">
        <div class="controls-inner">
          <div class="control-group">
            <label for="user-scope-select">User</label>
            <StrategySelect
              v-model="activeUserId"
              trigger-id="user-scope-select"
              :options="userOptions"
              @change="handleUserChange"
            />
          </div>

          <div class="control-group">
            <label for="strategy-select">Strategy</label>
            <StrategySelect
              v-model="memoryStrategy"
              trigger-id="strategy-select"
              :options="strategyOptions"
              @change="handleSettingsChange"
            />
          </div>

          <div
            v-if="
              memoryStrategy === 'window' ||
              memoryStrategy === 'summary_buffer' ||
              memoryStrategy === 'entity' ||
              memoryStrategy === 'semantic' ||
              memoryStrategy === 'episodic'
            "
            class="control-group"
          >
            <label for="window-size">Window N</label>
            <div class="window-stepper">
              <button
                type="button"
                class="stepper-btn"
                aria-label="Decrease window size"
                @click="adjustWindowSize(-1)"
              >
                <span class="material-symbols-outlined stepper-icon" aria-hidden="true">remove</span>
              </button>
              <input
                id="window-size"
                v-model.number="windowSize"
                type="number"
                min="1"
                max="100"
                @change="handleSettingsChange"
              />
              <button
                type="button"
                class="stepper-btn"
                aria-label="Increase window size"
                @click="adjustWindowSize(1)"
              >
                <span class="material-symbols-outlined stepper-icon" aria-hidden="true">add</span>
              </button>
            </div>
          </div>

          <button
            type="button"
            role="switch"
            :aria-checked="longTermEnabled"
            class="ltm-switch-btn"
            :class="{ active: longTermEnabled }"
            title="Share durable user facts across conversations"
            @click="toggleLongTerm"
          >
            <span class="switch-track" aria-hidden="true">
              <span class="switch-thumb" />
            </span>
            <span class="switch-label">Long-Term</span>
          </button>

          <button
            type="button"
            class="inspector-btn"
            :class="{ active: showInspector }"
            @click="showInspector = !showInspector"
          >
            <span class="material-symbols-outlined pill-icon" aria-hidden="true">
              {{ showInspector ? 'visibility_off' : 'visibility' }}
            </span>
            <span>{{ showInspector ? 'Hide Inspector' : 'Inspect Memory' }}</span>
          </button>
        </div>
      </section>

      <!-- Collapsible Memory Inspector -->
      <section v-if="showInspector" class="inspector-wrap">
        <div class="inspector-card">
          <div class="memory-block">
            <div class="memory-block-head space-between">
              <div class="head-left">
                <strong>Long-Term User Memories ({{ longTermMemories.length }})</strong>
                <span class="memory-meta">user: {{ activeUserId }} · scope: user</span>
              </div>
              <div class="head-actions">
                <button
                  v-if="activeConversationId"
                  type="button"
                  class="mini-pill-btn"
                  title="Clear derived memories for this thread (keeps long-term facts)"
                  @click="handleClearThreadMemory"
                >
                  Clear Thread Memory
                </button>
                <button
                  v-if="longTermMemories.length"
                  type="button"
                  class="mini-pill-btn danger"
                  @click="handleClearAllLongTerm"
                >
                  Clear Long-Term
                </button>
              </div>
            </div>

            <form class="ltm-add-form" @submit.prevent="handleAddLongTermMemory">
              <input
                v-model="newLongTermFact"
                type="text"
                class="ltm-input"
                placeholder="Add cross-session memory manually (e.g. Prefers Python)..."
              />
              <button type="submit" class="mini-pill-btn primary" :disabled="!newLongTermFact.trim()">
                Save Fact
              </button>
            </form>

            <div v-if="longTermMemories.length" class="chip-grid">
              <div
                v-for="mem in longTermMemories"
                :key="mem.id"
                class="memory-row ltm-row"
                :class="{ superseded: !mem.is_active }"
              >
                <span class="memory-tag">
                  {{ mem.category }}
                  <em>{{ mem.scope }}</em>
                  <em v-if="!mem.is_active">inactive</em>
                </span>
                <span class="memory-text">{{ mem.fact_text }}</span>
                <div class="row-actions">
                  <button
                    type="button"
                    class="icon-mini-btn"
                    :title="mem.is_active ? 'Deactivate' : 'Activate'"
                    @click="handleToggleLongTermItem(mem)"
                  >
                    <span class="material-symbols-outlined" aria-hidden="true">
                      {{ mem.is_active ? 'pause_circle' : 'play_circle' }}
                    </span>
                  </button>
                  <button
                    type="button"
                    class="icon-mini-btn danger"
                    title="Delete memory"
                    @click="handleDeleteLongTermItem(mem.id)"
                  >
                    <span class="material-symbols-outlined" aria-hidden="true">delete</span>
                  </button>
                </div>
              </div>
            </div>
            <p v-else class="memory-empty-note">
              No cross-session facts saved yet for {{ activeUserId }}. Turn on Long-Term and share a preference or add one above.
            </p>
          </div>

          <div v-if="lastMemoryDebug?.retrieved_long_term?.length" class="memory-block">
            <div class="memory-block-head">
              <strong>Retrieved Long-Term Memories for Latest Query</strong>
            </div>
            <div class="chip-grid">
              <div
                v-for="hit in lastMemoryDebug.retrieved_long_term"
                :key="hit.id"
                class="memory-row"
              >
                <span class="memory-tag similarity">
                  {{ hit.similarity !== null ? `${Math.round(hit.similarity * 100)}%` : '' }}
                </span>
                <span class="memory-text">{{ hit.fact_text }}</span>
              </div>
            </div>
          </div>

          <div v-if="storedSummary?.summary_text" class="memory-block">
            <div class="memory-block-head">
              <strong>Stored PostgreSQL Summary</strong>
              <span class="memory-meta">
                {{ storedSummary.message_count_summarized }} messages compressed
              </span>
            </div>
            <p class="memory-body">{{ storedSummary.summary_text }}</p>
          </div>

          <div v-if="storedEntities.length" class="memory-block">
            <div class="memory-block-head">
              <strong>Extracted Entities ({{ storedEntities.length }})</strong>
            </div>
            <div class="chip-grid">
              <div v-for="entity in storedEntities" :key="entity.id" class="memory-row">
                <span class="memory-tag">
                  {{ entity.entity_name }}
                  <em>{{ entity.entity_type }}</em>
                </span>
                <span class="memory-text">{{ (entity.facts || []).join('; ') }}</span>
              </div>
            </div>
          </div>

          <div v-if="storedSemantic.length" class="memory-block">
            <div class="memory-block-head">
              <strong>Semantic Memories in pgvector ({{ storedSemantic.length }})</strong>
            </div>
            <div class="chip-grid">
              <div
                v-for="mem in storedSemantic"
                :key="mem.id"
                class="memory-row"
                :class="{ superseded: !mem.is_active }"
              >
                <span class="memory-tag">
                  {{ mem.category }}
                  <em v-if="!mem.is_active">superseded</em>
                </span>
                <span class="memory-text">{{ mem.fact_text }}</span>
              </div>
            </div>
          </div>

          <div v-if="lastMemoryDebug?.retrieved_semantic?.length" class="memory-block">
            <div class="memory-block-head">
              <strong>Retrieved for Latest Query (Cosine Similarity)</strong>
            </div>
            <div class="chip-grid">
              <div
                v-for="hit in lastMemoryDebug.retrieved_semantic"
                :key="hit.id"
                class="memory-row"
              >
                <span class="memory-tag similarity">
                  {{ hit.similarity !== null ? `${Math.round(hit.similarity * 100)}%` : '' }}
                </span>
                <span class="memory-text">{{ hit.fact_text }}</span>
              </div>
            </div>
          </div>

          <div v-if="storedEpisodes.length" class="memory-block">
            <div class="memory-block-head">
              <strong>Episodic Memories ({{ storedEpisodes.length }})</strong>
            </div>
            <div class="chip-grid">
              <div v-for="ep in storedEpisodes" :key="ep.id" class="memory-row">
                <span class="memory-tag">
                  {{ ep.title }}
                  <em>{{ new Date(ep.occurred_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) }}</em>
                </span>
                <span class="memory-text">
                  {{ ep.event_summary }}<template v-if="ep.outcome"> &rarr; {{ ep.outcome }}</template>
                </span>
              </div>
            </div>
          </div>

          <div v-if="lastMemoryDebug?.retrieved_episodes?.length" class="memory-block">
            <div class="memory-block-head">
              <strong>Retrieved Episodes for Latest Query</strong>
            </div>
            <div class="chip-grid">
              <div
                v-for="ep in lastMemoryDebug.retrieved_episodes"
                :key="ep.id"
                class="memory-row"
              >
                <span class="memory-tag similarity">
                  {{ ep.similarity !== null ? `${Math.round(ep.similarity * 100)}%` : 'recent' }}
                </span>
                <span class="memory-text">{{ ep.title }}: {{ ep.event_summary }}</span>
              </div>
            </div>
          </div>

          <div v-if="!lastMemoryDebug" class="inspector-empty">
            Send a message to inspect what context was kept, retrieved, or sent to Gemini.
          </div>
          <div v-else>
            <div class="inspector-metrics">
              <span><strong>Strategy:</strong> {{ lastMemoryDebug.strategy }}</span>
              <span v-if="lastMemoryDebug.window_size">
                <strong>Window N:</strong> {{ lastMemoryDebug.window_size }}
              </span>
              <span><strong>In History:</strong> {{ lastMemoryDebug.total_history_messages }}</span>
              <span><strong>Sent to LLM:</strong> {{ lastMemoryDebug.messages_sent_to_llm }}</span>
              <span><strong>Dropped/Compressed:</strong> {{ lastMemoryDebug.dropped_messages }}</span>
            </div>
            <div class="prompt-list">
              <div
                v-for="(item, idx) in lastMemoryDebug.prompt_messages"
                :key="idx"
                class="prompt-item"
              >
                <span class="prompt-role">{{ item.role }}</span>
                <span class="prompt-content">{{ item.content }}</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      <!-- Scrollable Conversation Stream -->
      <main ref="messagesContainer" class="chat-scroll">
        <div class="chat-stream">
          <section v-if="messages.length === 0" class="greeting-banner">
            <h1>Learn LLM memory, in any light.</h1>
            <p>
              Royal blue for your prompts, verdigris teal for synthesis, and champagne gold for
              PostgreSQL + pgvector memory inspection.
            </p>
          </section>

          <ChatMessage v-for="msg in messages" :key="msg.id" :message="msg" />

          <div v-if="isLoading" class="typing-card">
            <span class="typing-dot" />
            <span class="typing-dot" />
            <span class="typing-dot" />
            <span class="typing-label">Gemini is thinking...</span>
          </div>
        </div>
      </main>

      <!-- Docked Floating Composer -->
      <div class="composer-dock">
        <div class="composer-inner">
          <div v-if="error" class="error-banner" role="alert">
            <span>{{ error }}</span>
            <button type="button" class="dismiss-btn" @click="error = null">Dismiss</button>
          </div>

          <div v-if="messages.length === 0" class="suggestion-chips">
            <button
              v-for="prompt in starterPrompts"
              :key="prompt"
              type="button"
              class="suggestion-chip"
              @click="submitText(prompt)"
            >
              {{ prompt }}
            </button>
          </div>

          <form class="composer-form" @submit.prevent="handleSend">
            <textarea
              ref="chatInput"
              v-model="draft"
              rows="1"
              placeholder="Ask Gemini anything, or pick a prompt above..."
              :disabled="isLoading"
              @keydown="handleKeydown"
            />
            <button type="submit" class="send-btn" :disabled="isLoading || !draft.trim()">
              <span>{{ isLoading ? 'Sending' : 'Send' }}</span>
              <span class="material-symbols-outlined send-icon" aria-hidden="true">
                arrow_upward
              </span>
            </button>
          </form>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.app-shell {
  height: 100vh;
  display: flex;
  background: var(--surface);
  color: var(--on-surface);
  overflow: hidden;
}

/* Left Vertical Rail */
.icon-rail {
  width: 68px;
  flex-shrink: 0;
  background: var(--surface-low);
  border-right: 1px solid var(--outline-variant);
  padding: 1.1rem 0.5rem;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: space-between;
}

.rail-top,
.rail-bottom {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 1.1rem;
}

.brand-mark {
  width: 42px;
  height: 42px;
  border-radius: 14px;
  background: var(--surface-lowest);
  border: 1px solid var(--outline-variant);
  display: grid;
  grid-template-columns: repeat(2, 10px);
  gap: 4px;
  align-content: center;
  justify-content: center;
}

.dot-royal,
.dot-verdigris,
.dot-champagne {
  width: 9px;
  height: 9px;
  border-radius: 999px;
}

.dot-royal {
  background: var(--brand-royal);
}

.dot-verdigris {
  background: var(--brand-verdigris);
}

.dot-champagne {
  background: var(--brand-champagne);
  grid-column: span 2;
  justify-self: center;
}

.rail-nav {
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
}

.rail-btn {
  width: 42px;
  height: 42px;
  border-radius: 14px;
  border: none;
  background: transparent;
  color: var(--on-surface-variant);
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  transition: background-color 100ms ease-out, color 100ms ease-out;
}

.rail-btn:hover {
  background: var(--surface-high);
}

.rail-btn.active {
  background: var(--primary-container);
  color: var(--on-primary-container);
}

.rail-round-btn {
  width: 38px;
  height: 38px;
  border-radius: 999px;
  background: var(--surface-container);
  border: 1px solid var(--outline-variant);
  color: var(--on-surface);
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  transition: background-color 100ms ease-out;
}

.rail-round-btn:hover {
  background: var(--surface-high);
}

.user-badge {
  width: 34px;
  height: 34px;
  border-radius: 999px;
  background: var(--secondary-container);
  color: var(--on-secondary-container);
  font-size: 0.72rem;
  font-weight: 700;
  display: flex;
  align-items: center;
  justify-content: center;
}

/* Main Stage */
.main-stage {
  flex: 1;
  min-width: 0;
  display: flex;
  flex-direction: column;
  background: var(--surface);
}

.top-header {
  background: var(--surface);
  border-bottom: 1px solid var(--outline-variant);
  padding: 0.85rem 1.5rem;
}

.header-inner {
  max-width: 780px;
  margin: 0 auto;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
}

.header-title-group {
  display: flex;
  align-items: center;
  gap: 0.65rem;
  min-width: 0;
}

.header-title {
  font-family: var(--font-display);
  font-size: 1.3rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--on-surface);
}

.db-chip {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.25rem 0.75rem;
  border-radius: 999px;
  background: var(--secondary-container);
  color: var(--on-secondary-container);
  font-size: 0.75rem;
  font-weight: 600;
}

.db-chip.warn {
  background: var(--tertiary-container);
  color: var(--on-tertiary-container);
}

.chip-icon,
.pill-icon {
  font-size: 16px;
}

.accent-ochre {
  color: var(--tertiary);
}

.header-actions {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  flex-shrink: 0;
}

.pill-btn {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.32rem 0.8rem;
  border-radius: 999px;
  background: var(--surface-container);
  border: 1px solid var(--outline-variant);
  color: var(--on-surface);
  font-family: var(--font-body);
  font-size: 0.76rem;
  font-weight: 500;
  cursor: pointer;
  transition: background-color 100ms ease-out;
}

.pill-btn.subtle {
  background: var(--surface-low);
}

.pill-btn:hover:not(:disabled) {
  background: var(--surface-high);
}

/* Controls Strip */
.controls-strip {
  background: var(--surface-low);
  border-bottom: 1px solid var(--outline-variant);
  padding: 0.55rem 1.5rem;
}

.controls-inner {
  max-width: 780px;
  margin: 0 auto;
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.85rem;
}

.control-group {
  display: flex;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.78rem;
  font-weight: 600;
  color: var(--on-surface-variant);
}

.window-stepper {
  display: inline-flex;
  align-items: center;
  border-radius: 999px;
  border: 1px solid var(--outline-variant);
  background: var(--surface-lowest);
  padding: 0.12rem 0.2rem;
  gap: 0.15rem;
}

.stepper-btn {
  width: 24px;
  height: 24px;
  border-radius: 999px;
  border: none;
  background: transparent;
  color: var(--on-surface-variant);
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  transition: background-color 100ms ease-out, color 100ms ease-out;
}

.stepper-btn:hover {
  background: var(--surface-high);
  color: var(--on-surface);
}

.stepper-icon {
  font-size: 15px;
}

.window-stepper input {
  width: 38px;
  border: none;
  background: transparent;
  color: var(--on-surface);
  font-family: var(--font-mono);
  font-size: 0.78rem;
  font-weight: 500;
  text-align: center;
  padding: 0.15rem 0;
}

.window-stepper input:focus {
  outline: none;
}

.inspector-btn {
  margin-left: auto;
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.3rem 0.8rem;
  border-radius: 999px;
  border: 1px solid var(--outline-variant);
  background: var(--surface-container);
  color: var(--on-surface);
  font-family: var(--font-body);
  font-size: 0.76rem;
  font-weight: 600;
  cursor: pointer;
}

.inspector-btn.active {
  background: var(--tertiary-container);
  color: var(--on-tertiary-container);
  border-color: transparent;
}

.ltm-switch-btn {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  padding: 0.25rem 0.7rem 0.25rem 0.35rem;
  border-radius: 999px;
  border: 1px solid var(--outline-variant);
  background: var(--surface-lowest);
  color: var(--on-surface-variant);
  font-family: var(--font-body);
  font-size: 0.76rem;
  font-weight: 600;
  cursor: pointer;
  transition: border-color 120ms ease-out, background-color 120ms ease-out, color 120ms ease-out;
}

.ltm-switch-btn.active {
  background: var(--secondary-container);
  color: var(--on-secondary-container);
  border-color: transparent;
}

.switch-track {
  width: 28px;
  height: 16px;
  border-radius: 999px;
  background: var(--surface-high);
  border: 1px solid var(--outline-variant);
  position: relative;
  transition: background-color 120ms ease-out;
}

.ltm-switch-btn.active .switch-track {
  background: var(--secondary);
  border-color: var(--secondary);
}

.switch-thumb {
  position: absolute;
  top: 1px;
  left: 1px;
  width: 12px;
  height: 12px;
  border-radius: 999px;
  background: var(--on-surface-variant);
  transition: transform 120ms ease-out, background-color 120ms ease-out;
}

.ltm-switch-btn.active .switch-thumb {
  transform: translateX(12px);
  background: #ffffff;
}

.memory-block-head.space-between {
  justify-content: space-between;
  flex-wrap: wrap;
}

.head-left,
.head-actions {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.45rem;
}

.ltm-add-form {
  display: flex;
  align-items: center;
  gap: 0.45rem;
  margin-bottom: 0.55rem;
}

.ltm-input {
  flex: 1;
  min-width: 0;
  padding: 0.35rem 0.75rem;
  border-radius: 999px;
  border: 1px solid var(--outline-variant);
  background: var(--surface-lowest);
  color: var(--on-surface);
  font-family: var(--font-body);
  font-size: 0.76rem;
}

.ltm-input:focus {
  outline: none;
  border-color: var(--primary);
}

.mini-pill-btn {
  padding: 0.25rem 0.65rem;
  border-radius: 999px;
  border: 1px solid var(--outline-variant);
  background: var(--surface-lowest);
  color: var(--on-surface);
  font-family: var(--font-body);
  font-size: 0.72rem;
  font-weight: 600;
  cursor: pointer;
}

.mini-pill-btn.primary {
  background: var(--primary);
  color: var(--on-primary);
  border-color: transparent;
}

.mini-pill-btn.danger {
  color: var(--error-text);
  border-color: var(--error-border);
}

.mini-pill-btn:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.ltm-row {
  justify-content: space-between;
}

.row-actions {
  display: inline-flex;
  align-items: center;
  gap: 0.2rem;
  margin-left: auto;
}

.icon-mini-btn {
  width: 24px;
  height: 24px;
  border-radius: 999px;
  border: none;
  background: transparent;
  color: var(--on-surface-variant);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
}

.icon-mini-btn span {
  font-size: 16px;
}

.icon-mini-btn:hover {
  background: var(--surface-high);
  color: var(--on-surface);
}

.icon-mini-btn.danger:hover {
  background: var(--error-bg);
  color: var(--error-text);
}

.memory-empty-note {
  font-size: 0.74rem;
  color: var(--on-surface-variant);
}

/* Inspector */
.inspector-wrap {
  padding: 0.75rem 1.5rem 0;
}

.inspector-card {
  max-width: 780px;
  margin: 0 auto;
  background: var(--surface-container);
  border: 1px solid var(--outline-variant);
  border-radius: 16px;
  padding: 0.9rem 1.1rem;
  max-height: 220px;
  overflow-y: auto;
  font-size: 0.78rem;
}

.memory-block {
  padding-bottom: 0.6rem;
  margin-bottom: 0.6rem;
  border-bottom: 1px solid var(--outline-variant);
}

.memory-block-head {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  margin-bottom: 0.3rem;
}

.memory-meta {
  font-family: var(--font-mono);
  font-size: 0.72rem;
  color: var(--secondary);
}

.memory-body {
  color: var(--on-surface);
  white-space: pre-wrap;
}

.chip-grid {
  display: flex;
  flex-direction: column;
  gap: 0.3rem;
}

.memory-row {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 0.45rem;
}

.memory-tag {
  font-weight: 600;
  color: var(--secondary);
}

.memory-tag em {
  font-style: normal;
  font-size: 0.68rem;
  padding: 0.05rem 0.35rem;
  border-radius: 999px;
  background: var(--surface-high);
  color: var(--on-surface-variant);
  margin-left: 0.25rem;
}

.memory-tag.similarity {
  font-family: var(--font-mono);
  color: var(--tertiary);
}

.memory-row.superseded .memory-text {
  text-decoration: line-through;
  color: var(--on-surface-variant);
}

.inspector-empty {
  color: var(--on-surface-variant);
}

.inspector-metrics {
  display: flex;
  flex-wrap: wrap;
  gap: 0.9rem;
  margin-bottom: 0.5rem;
  font-family: var(--font-mono);
  font-size: 0.73rem;
}

.prompt-list {
  display: flex;
  flex-direction: column;
  gap: 0.3rem;
}

.prompt-item {
  display: flex;
  gap: 0.45rem;
  align-items: baseline;
}

.prompt-role {
  flex-shrink: 0;
  font-family: var(--font-mono);
  text-transform: uppercase;
  font-size: 0.68rem;
  font-weight: 600;
  padding: 0.08rem 0.4rem;
  border-radius: 4px;
  background: var(--surface-high);
  color: var(--secondary);
}

.prompt-content {
  color: var(--on-surface-variant);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

/* Stream */
.chat-scroll {
  flex: 1;
  overflow-y: auto;
  padding: 1.75rem 1.5rem 2rem;
}

.chat-stream {
  max-width: 780px;
  margin: 0 auto;
  display: flex;
  flex-direction: column;
  gap: 1.4rem;
}

.greeting-banner {
  padding-bottom: 1.1rem;
  border-bottom: 1px solid var(--outline-variant);
}

.greeting-banner h1 {
  font-family: var(--font-display);
  font-size: clamp(1.75rem, 3vw, 2.35rem);
  line-height: 1.15;
  letter-spacing: -0.025em;
  margin-bottom: 0.45rem;
}

.greeting-banner p {
  font-size: 0.9rem;
  color: var(--on-surface-variant);
  max-width: 56ch;
}

.typing-card {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  align-self: flex-start;
  padding: 0.75rem 1rem;
  border-radius: 16px;
  background: var(--surface-low);
  border: 1px solid var(--outline-variant);
}

.typing-dot {
  width: 6px;
  height: 6px;
  border-radius: 999px;
  background: var(--secondary);
  animation: pulse 1.2s infinite ease-in-out;
}

.typing-dot:nth-child(2) {
  animation-delay: 0.2s;
}

.typing-dot:nth-child(3) {
  animation-delay: 0.4s;
}

.typing-label {
  margin-left: 0.35rem;
  font-size: 0.8rem;
  color: var(--on-surface-variant);
}

@keyframes pulse {
  0%,
  80%,
  100% {
    opacity: 0.35;
    transform: scale(0.9);
  }
  40% {
    opacity: 1;
    transform: scale(1.1);
  }
}

/* Docked Composer */
.composer-dock {
  background: var(--surface);
  border-top: 1px solid var(--outline-variant);
  padding: 0.75rem 1.5rem 1.15rem;
}

.composer-inner {
  max-width: 780px;
  margin: 0 auto;
  display: flex;
  flex-direction: column;
  gap: 0.55rem;
}

.error-banner {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.75rem;
  padding: 0.6rem 0.9rem;
  border-radius: 12px;
  background: var(--error-bg);
  color: var(--error-text);
  border: 1px solid var(--error-border);
  font-size: 0.82rem;
}

.dismiss-btn {
  background: transparent;
  color: inherit;
  border: 1px solid currentColor;
  border-radius: 999px;
  padding: 0.15rem 0.6rem;
  font-size: 0.74rem;
  cursor: pointer;
}

.suggestion-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
}

.suggestion-chip {
  padding: 0.32rem 0.8rem;
  border-radius: 999px;
  background: var(--surface-container);
  border: 1px solid var(--outline-variant);
  color: var(--on-surface);
  font-family: var(--font-body);
  font-size: 0.76rem;
  font-weight: 500;
  cursor: pointer;
  transition: background-color 100ms ease-out;
}

.suggestion-chip:hover {
  background: var(--surface-high);
}

.composer-form {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  padding: 0.45rem 0.55rem 0.45rem 1rem;
  border-radius: 24px;
  background: var(--surface-lowest);
  border: 1px solid var(--outline-variant);
  transition: border-color 120ms ease-out;
}

.composer-form:focus-within {
  border-color: var(--primary);
}

.composer-form textarea {
  flex: 1;
  resize: none;
  border: none;
  background: transparent;
  color: var(--on-surface);
  font-family: var(--font-body);
  font-size: 0.92rem;
  line-height: 1.45;
  padding: 0.35rem 0;
}

.composer-form textarea::placeholder {
  color: var(--on-surface-variant);
}

.composer-form textarea:focus {
  outline: none;
}

.send-btn {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.55rem 1.15rem;
  border-radius: 999px;
  border: none;
  background: var(--primary);
  color: var(--on-primary);
  font-family: var(--font-body);
  font-size: 0.85rem;
  font-weight: 600;
  cursor: pointer;
  flex-shrink: 0;
  transition: opacity 100ms ease-out;
}

.send-btn:hover:not(:disabled) {
  opacity: 0.9;
}

.send-btn:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.send-icon {
  font-size: 18px;
}

@media (max-width: 900px) {
  .app-shell {
    flex-direction: column;
    height: auto;
    min-height: 100vh;
  }

  .icon-rail {
    display: none;
  }

  .db-chip,
  .pill-label {
    display: none;
  }
}
</style>
