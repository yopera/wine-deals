"""Build the VINTEL site: run the scoring engine, then embed its output in the page.
Usage: python3 build_site.py <catalog.json> <out dir> [github]"""
import json, os, subprocess, sys
B = os.path.dirname(os.path.abspath(__file__))
cat, out = sys.argv[1], sys.argv[2]; gh = len(sys.argv) > 3 and sys.argv[3] == 'github'
os.makedirs(out, exist_ok=True)
subprocess.run([sys.executable, B + '/vintel_engine.py', cat, out + '/data.json', B + '/params.json'], check=True, stdout=subprocess.DEVNULL)
d = open(out + '/data.json').read(); json.loads(d)
t = open(B + '/index.template.html').read()
if gh:
    t = t.replace('<!--HEAD-EXTRA-->', '<meta name="mobile-web-app-capable" content="yes">\n<meta name="theme-color" content="#f6f3ee">\n<meta name="apple-mobile-web-app-title" content="VINTEL">\n<link rel="apple-touch-icon" href="icons/apple-touch-icon.png">\n<link rel="icon" href="icons/icon-192.png">\n<link rel="manifest" href="manifest.webmanifest">')
    t = t.replace('<!--BODY-EXTRA-->', "<script>if('serviceWorker' in navigator)addEventListener('load',()=>navigator.serviceWorker.register('sw.js'))</script>")
open(out + '/index.html', 'w').write(t.replace('__DATA__', d.replace('</', '<\\/')))
print('ok', out, os.path.getsize(out + '/index.html'))
