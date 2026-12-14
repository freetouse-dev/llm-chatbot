import DOMPurify from 'dompurify'
import { marked } from 'marked'

marked.setOptions({
  breaks: true,
  gfm: true,
})

/**
 * Convert LLM Markdown text (e.g., **bold**, lists, code blocks) into sanitized HTML.
 */
export function renderMarkdown(text) {
  if (!text) return ''
  const rawHtml = marked.parse(String(text))
  return DOMPurify.sanitize(rawHtml, {
    USE_PROFILES: { html: true },
  })
}
