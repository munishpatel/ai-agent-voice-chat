import { NAV_ITEMS, type PageId } from '../../navigation'
import { BackendStatus } from '../BackendStatus/BackendStatus'

interface SidebarProps {
  activePage: PageId
  onNavigate: (page: PageId) => void
}

export function Sidebar({ activePage, onNavigate }: SidebarProps) {
  return (
    <aside className="flex w-65 shrink-0 flex-col border-r-[1.5px] border-ink">
      <h1 className="border-b-[1.5px] border-ink px-5 pt-6 pb-5 text-[1.375rem] font-semibold">
        Support System
      </h1>

      <nav className="flex flex-col gap-1 px-3 py-5">
        {NAV_ITEMS.map(({ id, label }) => (
          <button
            key={id}
            type="button"
            aria-current={id === activePage ? 'page' : undefined}
            onClick={() => onNavigate(id)}
            className="rounded-lg px-3 py-2 text-left text-lg transition-colors hover:bg-hover aria-[current=page]:bg-hover aria-[current=page]:font-semibold"
          >
            {label}
          </button>
        ))}
      </nav>

      <footer className="mt-auto border-t-[1.5px] border-ink px-5 py-4">
        <BackendStatus />
      </footer>
    </aside>
  )
}
