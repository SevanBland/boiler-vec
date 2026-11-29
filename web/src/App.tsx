import { type FormEvent, useRef, useState } from 'react'
import { type CourseHit, searchCourses } from './api.ts'

const EXAMPLES = [
  'build websites and apps',
  'the ethics of artificial intelligence',
  'how the stock market works',
  'soil, plants, and farming',
  'get better at public speaking',
  'statistics for biologists',
]

type Status = 'idle' | 'loading' | 'done' | 'error'

function formatCredits(credits: number): string {
  if (!credits) return 'Credits vary'
  return `${credits} ${credits === 1 ? 'credit' : 'credits'}`
}

function CourseCard({ course }: { course: CourseHit }) {
  const percent = Math.max(0, Math.round(course.score * 100))
  return (
    <li className="card">
      <div className="card-top">
        <span className="code">{course.code}</span>
        <span className="score" title="Cosine similarity between your search and this course">
          {percent}% match
        </span>
      </div>
      <h3 className="title">{course.title}</h3>
      <p className="meta">
        {formatCredits(course.credits)} · {course.subject_name}
        {course.level > 0 && ` · ${course.level}-level`}
      </p>
      <div className="bar" aria-hidden="true">
        <span style={{ width: `${percent}%` }} />
      </div>
    </li>
  )
}

export default function App() {
  const [query, setQuery] = useState('')
  const [lastQuery, setLastQuery] = useState('')
  const [results, setResults] = useState<CourseHit[]>([])
  const [status, setStatus] = useState<Status>('idle')
  const [error, setError] = useState('')
  const inFlight = useRef<AbortController | null>(null)

  async function runSearch(text: string) {
    const q = text.trim()
    if (!q) return
    // Cancel the previous request so a slow, older response can't arrive
    // late and replace the results of a newer search.
    inFlight.current?.abort()
    const controller = new AbortController()
    inFlight.current = controller
    setStatus('loading')
    setError('')
    setLastQuery(q)
    try {
      const data = await searchCourses(q, controller.signal)
      setResults(data.results)
      setStatus('done')
    } catch (err) {
      if (controller.signal.aborted) return
      setError(err instanceof Error ? err.message : 'Something went wrong.')
      setStatus('error')
    }
  }

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    void runSearch(query)
  }

  function tryExample(example: string) {
    setQuery(example)
    void runSearch(example)
  }

  return (
    <div className="page">
      <header className="hero">
        <h1>
          Boiler<span>Vec</span>
        </h1>
        <p className="tagline">
          Describe what you want to learn. Get matching Purdue courses for Spring 2027.
        </p>
        <form className="search" role="search" onSubmit={onSubmit}>
          <label htmlFor="q" className="visually-hidden">
            Describe a course
          </label>
          <input
            id="q"
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="e.g. learn how computers talk over networks"
            maxLength={200}
            autoComplete="off"
            autoFocus
          />
          <button type="submit" disabled={status === 'loading' || !query.trim()}>
            {status === 'loading' ? 'Searching…' : 'Search'}
          </button>
        </form>
        {status === 'idle' && (
          <div className="examples">
            <span>Try:</span>
            {EXAMPLES.map((example) => (
              <button key={example} type="button" onClick={() => tryExample(example)}>
                {example}
              </button>
            ))}
          </div>
        )}
      </header>

      <main aria-live="polite" aria-busy={status === 'loading'}>
        {status === 'error' && <p className="notice error">{error}</p>}
        {status === 'done' && results.length === 0 && (
          <p className="notice">No courses found for “{lastQuery}”.</p>
        )}
        {results.length > 0 && status !== 'error' && (
          <>
            <p className="summary">
              Top {results.length} courses for <strong>“{lastQuery}”</strong>
            </p>
            <ol className={`results${status === 'loading' ? ' stale' : ''}`}>
              {results.map((course) => (
                <CourseCard key={`${course.code}-${course.title}`} course={course} />
              ))}
            </ol>
          </>
        )}
      </main>

      <footer>
        <p>
          Search runs on <strong>BoilerVec</strong>, a vector database written from scratch in
          Python: HNSW graph search plus a crash-safe write-ahead log.{' '}
          <a href="https://github.com/SevanBland/boiler-vec">Source on GitHub</a>.
        </p>
        <p className="fineprint">
          Course data from Purdue.io. Not affiliated with or endorsed by Purdue University.
        </p>
      </footer>
    </div>
  )
}
