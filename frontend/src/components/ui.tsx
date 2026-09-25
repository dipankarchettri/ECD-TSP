import type { ReactNode } from 'react'
import { PHASE_LABELS, type Phase } from '../lib/live'

export function Card({ title, subtitle, actions, children, className = '', flush = false }: {
  title?: ReactNode
  subtitle?: ReactNode
  actions?: ReactNode
  children: ReactNode
  className?: string
  flush?: boolean
}) {
  return (
    <section className={`card ${flush ? 'card--flush' : ''} ${className}`}>
      {(title || actions) && (
        <header className="card-head">
          <div>
            {title && <h2 className="card-title">{title}</h2>}
            {subtitle && <p className="card-sub">{subtitle}</p>}
          </div>
          {actions && <div className="card-actions">{actions}</div>}
        </header>
      )}
      {children}
    </section>
  )
}

export function Stat({ label, value, hint, tone }: { label: string; value: ReactNode; hint?: ReactNode; tone?: 'good' | 'warn' | 'danger' }) {
  return (
    <div className={`stat ${tone ? `stat--${tone}` : ''}`}>
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
      {hint && <div className="stat-hint">{hint}</div>}
    </div>
  )
}

export function Badge({ children, tone = 'neutral' }: { children: ReactNode; tone?: 'neutral' | 'info' | 'good' | 'warn' | 'danger' }) {
  return <span className={`badge badge--${tone}`}>{children}</span>
}

const PHASE_TONE: Record<Phase, 'neutral' | 'info' | 'good' | 'warn' | 'danger'> = {
  idle: 'neutral',
  solving: 'info',
  running: 'good',
  done: 'neutral',
  stopped: 'warn',
  error: 'danger',
}

export function PhaseBadge({ phase }: { phase: Phase }) {
  return (
    <span className={`badge badge--${PHASE_TONE[phase]} phase-badge`}>
      {(phase === 'running' || phase === 'solving') && <span className="pulse-dot" />}
      {PHASE_LABELS[phase]}
    </span>
  )
}

export function Progress({ value, tone }: { value: number; tone?: 'brand' | 'warn' }) {
  return (
    <div className="progress">
      <div className={`progress-fill-bar ${tone === 'warn' ? 'progress--warn' : ''}`} style={{ width: `${Math.max(0, Math.min(100, value))}%` }} />
    </div>
  )
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="empty">
      <div className="empty-title">{title}</div>
      {children && <div className="empty-body">{children}</div>}
    </div>
  )
}

export function PageHeader({ eyebrow, title, children }: { eyebrow: string; title: string; children?: ReactNode }) {
  return (
    <header className="page-head">
      <div>
        <div className="page-eyebrow">{eyebrow}</div>
        <h1 className="page-title">{title}</h1>
      </div>
      {children && <div className="page-head-actions">{children}</div>}
    </header>
  )
}

export function Segmented<T extends string | number>({ value, options, onChange, disabled }: {
  value: T
  options: { value: T; label: ReactNode; title?: string }[]
  onChange: (v: T) => void
  disabled?: boolean
}) {
  return (
    <div className="segmented" role="radiogroup">
      {options.map((o) => (
        <button
          key={String(o.value)}
          type="button"
          role="radio"
          aria-checked={o.value === value}
          title={o.title}
          className={o.value === value ? 'on' : ''}
          disabled={disabled}
          onClick={() => onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}
