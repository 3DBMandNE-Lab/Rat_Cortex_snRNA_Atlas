import urllib.request,time
def get(url,data=None,tries=8):
    for k in range(tries):
        try: return urllib.request.urlopen(url,data,timeout=120).read()
        except Exception as e:
            time.sleep(2*(k+1))
    raise RuntimeError(url)
