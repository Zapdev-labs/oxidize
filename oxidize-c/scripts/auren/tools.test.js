import { expect, test } from 'bun:test';
import { parseCall } from './tools.js';

const schemas = new Map([['read', { type: 'object', required: ['path'], additionalProperties: false,
  properties: { path: { type: 'string' }, range: { type: 'array' }, limit: { type: 'integer' }, raw: { type: 'boolean' } },
}]]);
const input = `<atem:function_calls>
<atem:invoke name="read">
<atem:parameter name="path"> 01<foo>&bar
 </atem:parameter>
<atem:parameter name="range">[1, 9]</atem:parameter>
<atem:parameter name="limit">3</atem:parameter>
<atem:parameter name="raw">false</atem:parameter>
</atem:invoke>
</atem:function_calls>`;
test('ATEM preserves whitespace and non-XML strings, and converts typed fields', () => {
  const call = parseCall('read', input, schemas);
  expect(JSON.parse(call.function.arguments)).toEqual({ path: ' 01<foo>&bar\n ', range: [1, 9], limit: 3, raw: false });
});
test('quoted examples and unrequested tools cannot become calls', () => {
  for (const recipient of ['user', 'self', 'commentary', 'write']) expect(() => parseCall(recipient, input, schemas)).toThrow();
  expect(() => parseCall('read', input, new Map())).toThrow();
  expect(() => parseCall('tool', input.replace('name="read"', 'name="bash"'), schemas)).toThrow();
});
test('truncated, duplicated or mistyped arguments never become executable', () => {
  for (const malformed of [input.slice(0, -5), input + input, input.replace('>3<', '>3.25<'), input.replace('name="raw"', 'name="path"')]) {
    expect(() => parseCall('read', malformed, schemas)).toThrow();
  }
});
