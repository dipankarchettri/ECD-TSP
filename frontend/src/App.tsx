import { useState } from 'react'
import { PageHeader } from './components/ui'
import Overview from './components/Overview'
import InstanceMap from './components/InstanceMap'
import DataSources from './components/DataSources'
import Terrain from './components/Terrain'
import ChargingLP from './components/ChargingLP'
import EnergyModel from './components/EnergyModel'
import GAMechanics from './components/GAMechanics'
import BenchmarkValidation from './components/BenchmarkValidation'

type TabKey = 'overview' | 'map' | 'data' | 'terrain' | 'lp' | 'energy' | 'ga' | 'benchmark'

const tabs: { key: TabKey; label: string }[] = [
  { key: 'overview', label: 'Overview' },
  { key: 'map', label: 'Instance Map' },
  { key: 'data', label: 'Data Sources' },
  { key: 'terrain', label: 'Terrain' },
  { key: 'lp', label: 'Charging LP' },
  { key: 'energy', label: 'Energy Model' },
  { key: 'ga', label: 'GA Mechanics' },
  { key: 'benchmark', label: 'Benchmark Validation' },
]

/** Methods explainer: the static walkthrough of the model and algorithm
 * components, one tab per piece. */
export default function App() {
  const [tab, setTab] = useState<TabKey>('overview')

  return (
    <div className="page methods">
      <PageHeader eyebrow="Methods" title="How the solver works" />

      <nav className="tabs">
        {tabs.map((item) => (
          <button key={item.key} className={item.key === tab ? 'tab active' : 'tab'} onClick={() => setTab(item.key)}>
            {item.label}
          </button>
        ))}
      </nav>

      <div className="content">
        {tab === 'overview' && <Overview />}
        {tab === 'map' && <InstanceMap />}
        {tab === 'data' && <DataSources />}
        {tab === 'terrain' && <Terrain />}
        {tab === 'lp' && <ChargingLP />}
        {tab === 'energy' && <EnergyModel />}
        {tab === 'ga' && <GAMechanics />}
        {tab === 'benchmark' && <BenchmarkValidation />}
      </div>
    </div>
  )
}
