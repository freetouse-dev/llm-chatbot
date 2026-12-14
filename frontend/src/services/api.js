import axios from 'axios'

const apiClient = axios.create({
  baseURL: '/api',
  headers: {
    'Content-Type': 'application/json',
  },
  timeout: 60000,
})

export async function checkHealth() {
  const response = await apiClient.get('/health')
  return response.data
}

export async function checkDbHealth() {
  const response = await apiClient.get('/health/db')
  return response.data
}

export async function listConversations(userId = 'default_user') {
  const response = await apiClient.get('/conversations', {
    params: { user_id: userId },
  })
  return response.data
}

export async function createConversation(payload = {}) {
  const response = await apiClient.post('/conversations', payload)
  return response.data
}

export async function getConversation(conversationId, userId = 'default_user') {
  const response = await apiClient.get(`/conversations/${conversationId}`, {
    params: { user_id: userId },
  })
  return response.data
}

export async function updateConversation(conversationId, payload, userId = 'default_user') {
  const response = await apiClient.patch(`/conversations/${conversationId}`, payload, {
    params: { user_id: userId },
  })
  return response.data
}

export async function deleteConversation(conversationId, userId = 'default_user') {
  await apiClient.delete(`/conversations/${conversationId}`, {
    params: { user_id: userId },
  })
}

export async function getConversationSummary(conversationId, userId = 'default_user') {
  const response = await apiClient.get(`/memory/${conversationId}/summary`, {
    params: { user_id: userId },
  })
  return response.data
}

export async function getConversationEntities(conversationId, userId = 'default_user') {
  const response = await apiClient.get(`/memory/${conversationId}/entities`, {
    params: { user_id: userId },
  })
  return response.data
}

export async function getConversationSemanticMemories(
  conversationId,
  userId = 'default_user',
) {
  const response = await apiClient.get(`/memory/${conversationId}/semantic`, {
    params: { user_id: userId, include_inactive: true },
  })
  return response.data
}

export async function getConversationEpisodes(conversationId, userId = 'default_user') {
  const response = await apiClient.get(`/memory/${conversationId}/episodes`, {
    params: { user_id: userId },
  })
  return response.data
}

export async function clearConversationMemory(conversationId, userId = 'default_user') {
  const response = await apiClient.delete(`/memory/${conversationId}`, {
    params: { user_id: userId },
  })
  return response.data
}

export async function getLongTermMemories(userId = 'default_user', includeInactive = true) {
  const response = await apiClient.get('/memory/long-term', {
    params: { user_id: userId, include_inactive: includeInactive },
  })
  return response.data
}

export async function createLongTermMemory(payload) {
  const response = await apiClient.post('/memory/long-term', payload)
  return response.data
}

export async function updateLongTermMemory(memoryId, payload, userId = 'default_user') {
  const response = await apiClient.patch(`/memory/long-term/${memoryId}`, payload, {
    params: { user_id: userId },
  })
  return response.data
}

export async function deleteLongTermMemory(memoryId, userId = 'default_user') {
  await apiClient.delete(`/memory/long-term/${memoryId}`, {
    params: { user_id: userId },
  })
}

export async function clearLongTermMemories(userId = 'default_user') {
  const response = await apiClient.delete('/memory/long-term', {
    params: { user_id: userId },
  })
  return response.data
}

export async function sendChatMessage(message, options = {}) {
  const payload = {
    message,
    user_id: options.userId || 'default_user',
    memory_strategy: options.memoryStrategy || 'buffer',
  }
  if (options.conversationId) {
    payload.conversation_id = options.conversationId
  }
  if (options.windowSize) {
    payload.window_size = Number(options.windowSize)
  }
  if (options.longTermEnabled !== undefined) {
    payload.long_term_enabled = Boolean(options.longTermEnabled)
  }
  if (options.systemPrompt) {
    payload.system_prompt = options.systemPrompt
  }
  const response = await apiClient.post('/chat', payload)
  return response.data
}

export default apiClient
