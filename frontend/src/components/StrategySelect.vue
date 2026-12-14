<script setup>
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'

const props = defineProps({
  modelValue: {
    type: String,
    required: true,
  },
  options: {
    type: Array,
    required: true,
  },
  triggerId: {
    type: String,
    default: 'strategy-select',
  },
})

const emit = defineEmits(['update:modelValue', 'change'])

const isOpen = ref(false)
const rootRef = ref(null)

const selectedOption = computed(() => {
  return props.options.find((opt) => opt.value === props.modelValue) || props.options[0]
})

function toggleMenu() {
  isOpen.value = !isOpen.value
}

function selectOption(value) {
  isOpen.value = false
  if (value !== props.modelValue) {
    emit('update:modelValue', value)
    emit('change', value)
  }
}

function handleClickOutside(event) {
  if (rootRef.value && !rootRef.value.contains(event.target)) {
    isOpen.value = false
  }
}

function handleKeydown(event) {
  if (event.key === 'Escape') {
    isOpen.value = false
  }
}

onMounted(() => {
  document.addEventListener('click', handleClickOutside)
  document.addEventListener('keydown', handleKeydown)
})

onBeforeUnmount(() => {
  document.removeEventListener('click', handleClickOutside)
  document.removeEventListener('keydown', handleKeydown)
})
</script>

<template>
  <div ref="rootRef" class="strategy-select">
    <button
      :id="triggerId"
      type="button"
      class="select-trigger"
      :aria-expanded="isOpen"
      aria-haspopup="listbox"
      @click="toggleMenu"
    >
      <span class="trigger-dot" aria-hidden="true" />
      <span class="trigger-text">{{ selectedOption?.label }}</span>
      <span
        class="material-symbols-outlined trigger-arrow"
        :class="{ rotated: isOpen }"
        aria-hidden="true"
      >
        expand_more
      </span>
    </button>

    <div v-if="isOpen" class="select-menu" role="listbox" :aria-labelledby="triggerId">
      <button
        v-for="opt in options"
        :key="opt.value"
        type="button"
        role="option"
        :aria-selected="opt.value === modelValue"
        class="select-option"
        :class="{ active: opt.value === modelValue }"
        @click="selectOption(opt.value)"
      >
        <div class="option-copy">
          <span class="option-label">{{ opt.label }}</span>
          <span v-if="opt.hint" class="option-hint">{{ opt.hint }}</span>
        </div>
        <span
          v-if="opt.value === modelValue"
          class="material-symbols-outlined option-check"
          aria-hidden="true"
        >
          check
        </span>
      </button>
    </div>
  </div>
</template>

<style scoped>
.strategy-select {
  position: relative;
  display: inline-block;
}

.select-trigger {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  padding: 0.32rem 0.75rem;
  border-radius: 999px;
  border: 1px solid var(--outline-variant);
  background: var(--surface-lowest);
  color: var(--on-surface);
  font-family: var(--font-body);
  font-size: 0.78rem;
  font-weight: 500;
  cursor: pointer;
  transition: background-color 100ms ease-out, border-color 100ms ease-out;
}

.select-trigger:hover {
  background: var(--surface-high);
}

.trigger-dot {
  width: 7px;
  height: 7px;
  border-radius: 999px;
  background: var(--secondary);
}

.trigger-arrow {
  font-size: 16px;
  color: var(--on-surface-variant);
  transition: transform 150ms ease-out;
}

.trigger-arrow.rotated {
  transform: rotate(180deg);
}

.select-menu {
  position: absolute;
  top: calc(100% + 6px);
  left: 0;
  z-index: 40;
  min-width: 265px;
  padding: 0.4rem;
  border-radius: 16px;
  background: var(--surface-low);
  border: 1px solid var(--outline-variant);
  box-shadow: 0 12px 28px rgba(0, 0, 0, 0.16);
  display: flex;
  flex-direction: column;
  gap: 0.2rem;
}

.select-option {
  width: 100%;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  padding: 0.5rem 0.75rem;
  border: none;
  border-radius: 12px;
  background: transparent;
  color: var(--on-surface);
  text-align: left;
  font-family: var(--font-body);
  cursor: pointer;
  transition: background-color 100ms ease-out;
}

.select-option:hover {
  background: var(--surface-high);
}

.select-option.active {
  background: var(--secondary-container);
  color: var(--on-secondary-container);
}

.option-copy {
  display: flex;
  flex-direction: column;
  gap: 0.08rem;
}

.option-label {
  font-size: 0.8rem;
  font-weight: 600;
}

.option-hint {
  font-size: 0.7rem;
  opacity: 0.8;
}

.option-check {
  font-size: 16px;
  flex-shrink: 0;
}
</style>
