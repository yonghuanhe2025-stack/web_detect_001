// Minimal qwebchannel bootstrap for QtWebEngine.
// If your environment already provides qwebchannel.js, you can replace this file.
(function() {
  if (window.QWebChannel) return;
  function QWebChannel(transport, initCallback) {
    var channel = this;
    channel.objects = {};
    transport.onmessage = function(event) {
      var data = event.data;
      if (typeof data === "string") data = JSON.parse(data);
      if (data.type === "init") {
        for (var objectName in data.objects) {
          channel.objects[objectName] = data.objects[objectName];
        }
        if (initCallback) initCallback(channel);
      }
    };
    transport.send(JSON.stringify({type: "init"}));
  }
  window.QWebChannel = QWebChannel;
})();
