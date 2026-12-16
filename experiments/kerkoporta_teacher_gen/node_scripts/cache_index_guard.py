"""Keep Apptainer's blob-cache index.json valid while parallel builds run (flame-8).

Concurrent builds can rewrite the index at the same time and leave the tail of a longer write after a shorter one
("invalid character '{' after top-level value"); every Docker-based build then fails. Every 20 s this checks the
file and, when it does not parse, keeps its first JSON document (the last complete write) and logs the repair.
"""
import json, os, time
PATH = "/tmp/jiahaoz4/kerkoporta/apptainer-cache/cache/blob/index.json"
LOG = "/tmp/jiahaoz4/kerkoporta/artifacts/teacher_gen/logs/cache_index_guard.log"
while True:
    try:
        text = open(PATH).read()
        try:
            json.loads(text)
        except json.JSONDecodeError as error:
            time.sleep(2)  # a write in progress: look again
            text = open(PATH).read()
            try:
                json.loads(text)
            except json.JSONDecodeError:
                doc, end = json.JSONDecoder().raw_decode(text)
                tmp = PATH + ".repair"
                open(tmp, "w").write(json.dumps(doc))
                os.replace(tmp, PATH)
                with open(LOG, "a") as log:
                    log.write(f"{time.strftime('%m-%d %H:%M:%S')} repaired ({error}); kept {len(doc.get('manifests', []))} manifests, dropped {len(text) - end} chars\n")
    except Exception as error:  # noqa: BLE001
        with open(LOG, "a") as log:
            log.write(f"{time.strftime('%m-%d %H:%M:%S')} check failed: {error!r}\n")
    time.sleep(20)
