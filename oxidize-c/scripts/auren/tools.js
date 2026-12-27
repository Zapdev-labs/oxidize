// The checkpoint uses one ATEM invocation per *addressed message*. User
// content, even a perfectly formatted example of an invocation, stays text.
export function parseCall(recipient, body, schemas) {
  const wrapper = /^\s*<atem:function_calls>\s*<atem:invoke name="([\w.-]+)">([\s\S]*?)<\/atem:invoke>\s*<\/atem:function_calls>\s*$/u.exec(body);
  if (!wrapper) throw Error('Invalid tool message');
  const [, name, fields] = wrapper;
  if ((recipient !== name && recipient !== 'tool') || !schemas.has(name)) throw Error('Unexpected tool');
  const schema = schemas.get(name);
  const args = Object.create(null);
  const parameter = /\s*<atem:parameter name="([^"\r\n]+)">([\s\S]*?)<\/atem:parameter>/uy;
  let i = 0;
  while (i < fields.length) {
    parameter.lastIndex = i;
    const match = parameter.exec(fields);
    if (!match) {
      if (fields.slice(i).trim()) throw Error('Invalid parameter');
      break;
    }
    i = parameter.lastIndex;
    const [, key, raw] = match;
    if (Object.hasOwn(args, key)) throw Error('Duplicate parameter');
    const spec = Object.hasOwn(schema.properties ?? {}, key) ? schema.properties[key] : null;
    if (!spec && schema.additionalProperties === false) throw Error('Unknown parameter');
    const types = [spec?.type, ...(spec?.anyOf ?? []).map(t => t.type), ...(spec?.oneOf ?? []).map(t => t.type)].flat().filter(Boolean);
    if (!types.length || types.includes('string')) {
      args[key] = raw;
    } else {
      const value = JSON.parse(raw);
      const kind = Array.isArray(value) ? 'array' : value === null ? 'null' : typeof value;
      if (!types.includes(kind) && !(Number.isInteger(value) && types.includes('integer'))) throw Error('Parameter type mismatch');
      args[key] = value;
    }
  }
  if (schema.required?.some(k => !Object.hasOwn(args, k))) throw Error('Missing parameter');
  return { id: 'call_' + crypto.randomUUID().replaceAll('-', ''), type: 'function', function: { name, arguments: JSON.stringify(args) } };
}
