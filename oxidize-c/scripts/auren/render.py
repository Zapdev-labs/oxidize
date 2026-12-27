import datetime
import json
import re
import sys
from pathlib import Path

from jinja2 import Environment, TemplateError

# The model's generation tags select spans for training; the text is unchanged.
source = Path('Auren-Flash-EXL3-4bit/chat_template.jinja').read_text()
env = Environment(trim_blocks=True, lstrip_blocks=True)
env.policies['json.dumps_kwargs'] = {'ensure_ascii': False}
template = env.from_string(re.sub(r'{%-? (?:end)?generation -?%}', '', source))


def invalid(message):
    raise ValueError(message)


# The gateway serializes requests. A line is always one JSON value, never a
# template or executable code. Oxidize adds the BOS token during encoding.
for line in sys.stdin.buffer:
    request = json.loads(line)
    try:
        prompt = template.render(
            messages=request['messages'], tools=request['tools'],
            reasoning_effort=request['effort'], response_format=request.get('format'),
            bos_token='', current_date=datetime.datetime.now(datetime.timezone.utc).date().isoformat(),
            add_generation_prompt=True, raise_exception=invalid,
        )
    except (ValueError, TypeError, AttributeError, TemplateError):
        prompt = None
    print(json.dumps(prompt), flush=True)
