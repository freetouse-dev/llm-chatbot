<script setup>
defineProps({
  conversations: {
    type: Array,
    required: true,
  },
  activeId: {
    type: String,
    default: null,
  },
  loading: {
    type: Boolean,
    default: false,
  },
})

const emit = defineEmits(['create', 'select', 'delete'])
</script>

<template>
  <aside class="sidebar">
    <div class="sidebar-header">
      <div class="sidebar-title-group">
        <span class="material-symbols-outlined sidebar-icon" aria-hidden="true">forum</span>
        <h2>Threads</h2>
      </div>
      <button type="button" class="new-chat-btn" :disabled="loading" @click="emit('create')">
        <span class="material-symbols-outlined btn-icon" aria-hidden="true">add</span>
        <span>New</span>
      </button>
    </div>

    <div class="conversation-list">
      <p v-if="conversations.length === 0" class="empty-list">
        No saved threads yet. Start chatting to create one.
      </p>

      <div
        v-for="conv in conversations"
        :key="conv.id"
        class="conv-item"
        :class="{ active: conv.id === activeId }"
        @click="emit('select', conv.id)"
      >
        <div class="conv-main">
          <div class="conv-title" :title="conv.title">{{ conv.title }}</div>
          <div class="conv-meta">
            <span>{{ conv.message_count }} msgs</span>
            <span>&middot;</span>
            <span class="strategy-tag">{{ conv.memory_strategy }}</span>
            <span v-if="conv.long_term_enabled" class="ltm-tag" title="Long-Term Memory enabled">
              + LTM
            </span>
          </div>
        </div>
        <button
          type="button"
          class="delete-btn"
          title="Delete thread"
          aria-label="Delete thread"
          @click.stop="emit('delete', conv.id)"
        >
          <span class="material-symbols-outlined delete-icon" aria-hidden="true">close</span>
        </button>
      </div>
    </div>
  </aside>
</template>

<style scoped>
.sidebar {
  width: 264px;
  flex-shrink: 0;
  background: var(--surface-low);
  border-right: 1px solid var(--outline-variant);
  display: flex;
  flex-direction: column;
  overflow: hidden;
  transition: background-color 120ms ease-out, border-color 120ms ease-out;
}

.sidebar-header {
  padding: 0.95rem 1rem;
  border-bottom: 1px solid var(--outline-variant);
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.5rem;
}

.sidebar-title-group {
  display: flex;
  align-items: center;
  gap: 0.45rem;
  color: var(--on-surface);
}

.sidebar-icon {
  font-size: 18px;
  color: var(--secondary);
}

.sidebar-header h2 {
  font-family: var(--font-display);
  font-size: 0.98rem;
  font-weight: 700;
}

.new-chat-btn {
  display: inline-flex;
  align-items: center;
  gap: 0.25rem;
  background: var(--surface-container);
  color: var(--on-surface);
  border: 1px solid var(--outline-variant);
  border-radius: 999px;
  padding: 0.3rem 0.7rem;
  font-family: var(--font-body);
  font-size: 0.76rem;
  font-weight: 600;
  cursor: pointer;
  transition: background-color 100ms ease-out;
}

.new-chat-btn:hover:not(:disabled) {
  background: var(--surface-high);
}

.new-chat-btn:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.btn-icon {
  font-size: 16px;
}

.conversation-list {
  flex: 1;
  overflow-y: auto;
  padding: 0.6rem;
  display: flex;
  flex-direction: column;
  gap: 0.35rem;
}

.empty-list {
  padding: 1.25rem 0.75rem;
  font-size: 0.8rem;
  color: var(--on-surface-variant);
  text-align: center;
}

.conv-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.45rem;
  padding: 0.6rem 0.75rem;
  border-radius: 14px;
  cursor: pointer;
  border: 1px solid transparent;
  transition: background-color 100ms ease-out, border-color 100ms ease-out;
}

.conv-item:hover {
  background: var(--surface-container);
}

.conv-item.active {
  background: var(--surface-high);
  border-color: var(--outline-variant);
}

.conv-main {
  min-width: 0;
  flex: 1;
}

.conv-title {
  font-size: 0.84rem;
  font-weight: 600;
  color: var(--on-surface);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.conv-meta {
  display: flex;
  gap: 0.35rem;
  font-family: var(--font-mono);
  font-size: 0.7rem;
  color: var(--on-surface-variant);
  margin-top: 0.15rem;
}

.strategy-tag {
  color: var(--secondary);
}

.ltm-tag {
  font-family: var(--font-mono);
  font-size: 0.66rem;
  color: var(--tertiary);
  font-weight: 600;
}

.delete-btn {
  flex-shrink: 0;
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
  opacity: 0.7;
}

.delete-btn:hover {
  background: var(--error-bg);
  color: var(--error-text);
  opacity: 1;
}

.delete-icon {
  font-size: 16px;
}

@media (max-width: 900px) {
  .sidebar {
    width: 100%;
    max-height: 185px;
    border-right: none;
    border-bottom: 1px solid var(--outline-variant);
  }
}
</style>
