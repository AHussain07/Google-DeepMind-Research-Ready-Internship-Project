/*
 * Runs the FastAPI backend and the Vite frontend together, so `npm run dev`
 * starts the whole application. Output from each is prefixed and coloured.
 * Press Ctrl+C to stop both.
 */
import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import process from 'node:process'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const backendDir = join(root, 'backend')
const isWin = process.platform === 'win32'
const venvPython = join(
  backendDir,
  '.venv',
  isWin ? 'Scripts' : 'bin',
  isWin ? 'python.exe' : 'python',
)
const combinedCert = join(backendDir, '.venv', 'cacert-combined.pem')

const children = []
let shuttingDown = false

function shutdown(code = 0) {
  if (shuttingDown) return
  shuttingDown = true
  for (const child of children) {
    try {
      child.kill()
    } catch {
      // already gone
    }
  }
  process.exit(code)
}

process.on('SIGINT', () => shutdown(0))
process.on('SIGTERM', () => shutdown(0))

function run(name, command, args, opts, colour) {
  const child = spawn(command, args, { ...opts, shell: false })
  const prefix = `\x1b[${colour}m[${name}]\x1b[0m `

  const pipe = (stream) => {
    let buffer = ''
    stream.on('data', (data) => {
      buffer += data.toString()
      const lines = buffer.split('\n')
      buffer = lines.pop()
      for (const line of lines) process.stdout.write(prefix + line + '\n')
    })
  }
  pipe(child.stdout)
  pipe(child.stderr)

  child.on('exit', (code) => {
    process.stdout.write(prefix + `stopped (exit code ${code})\n`)
    shutdown(code ?? 0)
  })
  child.on('error', (error) => {
    process.stdout.write(prefix + `failed to start: ${error.message}\n`)
    shutdown(1)
  })

  children.push(child)
}

// --- Backend --------------------------------------------------------------
if (!existsSync(venvPython)) {
  console.error(`\nBackend virtualenv not found at:\n  ${venvPython}\n`)
  console.error('Set it up first (from the backend folder):')
  console.error('  python -m venv .venv')
  console.error('  .venv\\Scripts\\activate')
  console.error('  pip install -r requirements.txt')
  console.error('\nSee backend/README.md for details.\n')
  process.exit(1)
}

const backendEnv = { ...process.env, PYTHONUNBUFFERED: '1' }
// Route TLS through the combined CA bundle when present, so the embedding
// model download and Gemini calls work behind HTTPS interception.
if (existsSync(combinedCert)) {
  backendEnv.REQUESTS_CA_BUNDLE = combinedCert
  backendEnv.SSL_CERT_FILE = combinedCert
}

run(
  'backend',
  venvPython,
  ['-m', 'uvicorn', 'app.main:app', '--port', '8000'],
  { cwd: backendDir, env: backendEnv },
  '36', // cyan
)

// --- Frontend -------------------------------------------------------------
const viteBin = join(root, 'node_modules', 'vite', 'bin', 'vite.js')
run('frontend', process.execPath, [viteBin], { cwd: root, env: process.env }, '35') // magenta
