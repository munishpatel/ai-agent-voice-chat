import type { SVGProps } from 'react'

const baseProps: SVGProps<SVGSVGElement> = {
  width: 20,
  height: 20,
  viewBox: '0 0 24 24',
  fill: 'none',
  stroke: 'currentColor',
  strokeWidth: 1.75,
  strokeLinecap: 'round',
  strokeLinejoin: 'round',
  'aria-hidden': true,
}

export function PlusIcon() {
  return (
    <svg {...baseProps}>
      <path d="M12 5v14M5 12h14" />
    </svg>
  )
}

export function MicIcon() {
  return (
    <svg {...baseProps}>
      <rect x="9" y="3" width="6" height="11" rx="3" />
      <path d="M5 11a7 7 0 0 0 14 0M12 18v3" />
    </svg>
  )
}

export function ChevronDownIcon() {
  return (
    <svg {...baseProps} width={14} height={14}>
      <path d="m6 9 6 6 6-6" />
    </svg>
  )
}

export function WaveformIcon() {
  return (
    <svg {...baseProps}>
      <path d="M3 11v2M7 8v8M11 4v16M15 8v8M19 10v4M21 11v2" />
    </svg>
  )
}

export function StopIcon() {
  return (
    <svg {...baseProps}>
      <rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor" />
    </svg>
  )
}
