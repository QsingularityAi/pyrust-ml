import {createServer} from 'node:http'
import {readFile} from 'node:fs/promises'
const types={html:'text/html',mjs:'text/javascript',wasm:'application/wasm',md:'text/plain',json:'application/json',txt:'text/plain'}
const port=Number(process.argv[2]||8082)
createServer(async(req,res)=>{
  try {
    const name=req.url.split('?')[0].slice(1)||'index.html'
    const type=types[name.split('.').at(-1)]
    if(!/^[\w.-]+$/.test(name)||typeof type!=='string') throw Error()
    const bytes=await readFile(new URL(name,import.meta.url))
    res.writeHead(200,{'Content-Type':type,'Cross-Origin-Opener-Policy':'same-origin',
      'Cross-Origin-Embedder-Policy':'require-corp','Cache-Control':'no-cache'})
    res.end(bytes)
  } catch {res.writeHead(404).end()}
}).listen(port,'127.0.0.1',()=>console.log('PyRust ML http://127.0.0.1:'+port))
