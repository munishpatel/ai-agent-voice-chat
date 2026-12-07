import { useEffect, useRef, type RefObject } from 'react'

/** How close to the bottom (px) still counts as "following" the conversation. */
const FOLLOW_THRESHOLD = 80

/**
 * Keeps a scroll container pinned to the bottom as `content` changes, unless the user has
 * scrolled up to read earlier messages.
 */
export function useAutoScroll<T extends HTMLElement>(content: unknown): RefObject<T | null> {
  const ref = useRef<T>(null)
  const following = useRef(true)

  useEffect(() => {
    const element = ref.current
    if (!element) return
    const onScroll = () => {
      const distance = element.scrollHeight - element.scrollTop - element.clientHeight
      following.current = distance < FOLLOW_THRESHOLD
    }
    element.addEventListener('scroll', onScroll, { passive: true })
    return () => element.removeEventListener('scroll', onScroll)
  }, [])

  useEffect(() => {
    const element = ref.current
    if (element && following.current) element.scrollTop = element.scrollHeight
  }, [content])

  return ref
}
