// All arithmetic, validation and readback finish before this wrapper runs.
// Only the JavaScript view objects are deferred. One buffer per prediction.
export const viewThreshold = 4096
export function rowViews(flat, width) {
  const rows = new Array(flat.length / width)
  const {buffer, byteOffset} = flat
  const stride = 4 * width
  let i = 0, pos = byteOffset
  for (; i + 4 <= rows.length; i += 4, pos += 4 * stride) {
    rows[i] = new Float32Array(buffer, pos, width)
    rows[i+1] = new Float32Array(buffer, pos + stride, width)
    rows[i+2] = new Float32Array(buffer, pos + 2 * stride, width)
    rows[i+3] = new Float32Array(buffer, pos + 3 * stride, width)
  }
  for (; i < rows.length; i++, pos += stride)
    rows[i] = new Float32Array(buffer, pos, width)
  return rows
}

const pending = Symbol('unread row')
export function defaultRows(flat, width) {
  const n = flat.length / width
  if (n < viewThreshold) return rowViews(flat, width)

  // Real own properties preserve enumeration, array iteration and deletion.
  // A private sentinel distinguishes unread rows from explicit undefined.
  const rows = new Array(n).fill(pending)
  function read(index) {
    const row = new Float32Array(flat.buffer, flat.byteOffset + 4 * index * width, width)
    rows[index] = row
    return row
  }
  return new Proxy(rows, {
    get(target, key, receiver) {
      const value = Reflect.get(target, key, receiver)
      return value === pending ? read(key) : value
    },
    getOwnPropertyDescriptor(target, key) {
      const descriptor = Reflect.getOwnPropertyDescriptor(target, key)
      if (descriptor?.value === pending) descriptor.value = read(key)
      return descriptor
    },
    defineProperty(target, key, descriptor) {
      // A partial descriptor (including freeze) must retain the old value.
      if (!('value' in descriptor) && Reflect.getOwnPropertyDescriptor(target, key)?.value === pending)
        read(key)
      return Reflect.defineProperty(target, key, descriptor)
    }
  })
}
