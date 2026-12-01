import { useState, type ReactNode } from 'react'
import { Sidebar } from './components/Sidebar/Sidebar'
import type { PageId } from './navigation'
import { OverviewPage } from './pages/OverviewPage'
import { PlaceholderPage } from './pages/PlaceholderPage'

const PAGES: Record<PageId, ReactNode> = {
  overview: <OverviewPage />,
  tools: <PlaceholderPage title="Tools" />,
  observability: <PlaceholderPage title="Observability" />,
  evals: <PlaceholderPage title="Evals" />,
}

export default function App() {
  const [activePage, setActivePage] = useState<PageId>('overview')

  return (
    <div className="h-full p-6">
      <div className="flex h-full overflow-hidden rounded-3xl border-[1.5px] border-ink">
        <Sidebar activePage={activePage} onNavigate={setActivePage} />
        <main className="min-w-0 flex-1 overflow-y-auto">{PAGES[activePage]}</main>
      </div>
    </div>
  )
}
