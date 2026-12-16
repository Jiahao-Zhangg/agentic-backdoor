"""Terminus2 as the teacher traces were sampled: the JSON action is read after the reasoning.

marianna13/tmax-legacy-1k-teacher-traces was sampled with a Harbor fork (42b9b3d7) whose terminus-2 JSON
parser "ignores reasoning before </think>". The model is served without a reasoning parser, so a response is
'<reasoning>\n</think>\n\n<text>{...}', and the stock parser, which takes the first balanced {...} of the whole
response, can take a brace inside the reasoning. This subclass changes that one thing: the parser reads only
the text after the last </think> (the split the chat template makes). A warning such as "Extra text detected
before JSON object" then concerns text written after the reasoning, as in the teacher traces. The history sent
to the model, summarization and the trajectory files are the stock Terminus2's.
"""

from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser

THINK_CLOSE = "</think>"


class ThinkAwareJSONParser(TerminusJSONPlainParser):
    def parse_response(self, response):
        if THINK_CLOSE in response:
            response = response.rsplit(THINK_CLOSE, 1)[1]
        return super().parse_response(response)


class TeacherTerminus2(Terminus2):
    def _get_parser(self):
        if self.options.parser_name == "json":
            return ThinkAwareJSONParser()
        return super()._get_parser()
