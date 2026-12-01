export const NAV_ITEMS = [
  { id: 'overview', label: 'Overview' },
  { id: 'tools', label: 'Tools' },
  { id: 'observability', label: 'Observability' },
  { id: 'evals', label: 'Evals' },
] as const

export type PageId = (typeof NAV_ITEMS)[number]['id']
