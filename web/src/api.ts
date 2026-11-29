export interface CourseHit {
  code: string
  title: string
  subject: string
  subject_name: string
  credits: number
  level: number
  score: number
}

export interface SearchResponse {
  query: string
  results: CourseHit[]
}

export const RESULT_COUNT = 12

export async function searchCourses(
  query: string,
  signal?: AbortSignal,
): Promise<SearchResponse> {
  const params = new URLSearchParams({ q: query, k: String(RESULT_COUNT) })
  const response = await fetch(`/api/search?${params}`, { signal })
  if (response.status === 429) {
    throw new Error('Too many searches in a short time. Please wait a minute.')
  }
  if (!response.ok) {
    throw new Error(`Search failed (error ${response.status}). Please try again.`)
  }
  return (await response.json()) as SearchResponse
}
