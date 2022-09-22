import json
from threading import Thread
import cherrypy
import time
import soundcapture
from setuptools import distutils

class C14WebService(object):
    def __init__(self) -> None:
        self.capture = soundcapture.SoundCapture()
        self.thread = Thread(target=self.mainloop, name='C14 server loop')
        self.thread.daemon = True
        self.thread.start()
        self.exit_thread = Thread(target=self.check_timer)
        self.exit_thread.daemon = True
        self.exit_thread.start()
        self.device_set = False

    @cherrypy.expose
    @cherrypy.tools.json_out()
    def audiovalues(self):
        self.capture.last_time = time.time()
        if self.capture.thread and not self.capture.thread.is_alive():
            self.capture.start_capture()
        output = self.capture.signals.copy()
        return json.dumps(output)
    
    @cherrypy.expose
    @cherrypy.tools.json_out()
    def stopstream(self):
        self.capture.stop_capture()
        return {"ans": True}
        
    @cherrypy.expose
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def setSpectrumMode(self):
        self.capture.last_time = time.time()
        data = cherrypy.request.json
        if data and "active" in data:
            param = json.loads(data)
            ans = self.capture.setSpectrumMode(param["active"])
        else:
            ans = False
        return {"ans": ans}
    
    @cherrypy.expose
    @cherrypy.tools.json_out()
    def startstream(self):
        self.capture.last_time = time.time()
        self.capture.start_capture()
        return {"ans": True}
    
    @cherrypy.expose
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def setDevice(self):
        self.capture.last_time = time.time()
        data = cherrypy.request.json
        if data and "id" in data:
            param = json.loads(data)
            ans = self.capture.setDevice(param["id"])
        else:
            ans = False
        self.device_set = ans
        return {"ans": ans}
    
    @cherrypy.expose
    @cherrypy.tools.json_out()
    def getDevices(self):
        self.capture.last_time = time.time()
        return json.dumps(self.capture.getDevices())
    
    @cherrypy.expose
    def shutdown(self):
        print("Exiting web service")
        cherrypy.engine.exit()
    
    def mainloop(self):
        print("Starting web service")
        
    
    def check_timer(self):
        """ Exit le serveur sur inactivité de plus de 10s
            a condition d'avoir déjà set le device """
        while not self.device_set or time.time() < self.capture.last_time +10:
            time.sleep(5)
        print("Exiting web service")
        cherrypy.engine.exit()
  
if __name__ == '__main__':
    config = {'server.socket_host': '127.0.0.1',
              'server.socket_port': 5005}
    cherrypy.config.update(config)
    service = C14WebService()
    cherrypy.quickstart(service)