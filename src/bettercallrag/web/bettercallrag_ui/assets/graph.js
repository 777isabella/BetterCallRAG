/* Knowledge Graph tab: shows the graph viewer (ported from ResearchRAG) for the
   selected folder. The viewer lives at /ui/graph-view and reads /api/kg/*. */
window.renderGraph = function (container, folderId, scopeText) {
  const params = new URLSearchParams({
    theme: document.documentElement.classList.contains('light') ? 'light' : 'dark',
  });
  if (folderId !== 'root') params.set('folders', folderId);   // subfolders are added by the API

  const frame = document.createElement('iframe');
  frame.className = 'graph-frame';
  frame.title = 'Knowledge graph: ' + scopeText;
  frame.src = '/ui/graph-view?' + params;
  container.append(frame);
};