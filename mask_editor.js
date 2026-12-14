const editors = new WeakMap();

function bounds([a, b]) {
  return [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1])];
}

function paint(context, {tool, size, points}, preview) {
  const erase = tool === "Eraser";
  context.globalCompositeOperation = preview && erase ? "destination-out" : "source-over";
  const color = !preview && erase ? "blue" : "red";
  context.fillStyle = color;
  context.strokeStyle = color;
  if (tool === "Rectangle") {
    context.fillRect(...bounds(points));
    return;
  }

  context.beginPath();
  if (points.length === 1) {
    context.arc(...points[0], size / 2, 0, 2 * Math.PI);
    context.fill();
    return;
  }
  context.lineWidth = size;
  context.lineCap = "round";
  context.lineJoin = "round";
  context.moveTo(...points[0]);
  for (const point of points.slice(1)) context.lineTo(...point);
  context.stroke();
}

function setup(root, canvas, data) {
  const image = root.querySelector("img");
  const board = root.querySelector(".board");
  const rectangle = root.querySelector(".rectangle");
  const undo = root.querySelector(".undo");
  const redo = root.querySelector(".redo");
  const edits = document.createElement("canvas");
  const base = new Image();
  const {width, height} = data;
  canvas.width = edits.width = width;
  canvas.height = edits.height = height;
  board.style.width = `${width}px`;
  board.style.aspectRatio = `${width} / ${height}`;
  const visible = canvas.getContext("2d");
  const changes = edits.getContext("2d");
  const strokes = data.strokes.slice();
  let cursor = data.cursor;
  let active;
  let options;
  let send;

  function render() {
    visible.clearRect(0, 0, width, height);
    changes.clearRect(0, 0, width, height);
    visible.globalCompositeOperation = "source-over";
    if (base.complete && base.naturalWidth) visible.drawImage(base, 0, 0);
    for (let i = 0; i < cursor; i++) {
      paint(visible, strokes[i], true);
      paint(changes, strokes[i], false);
    }
    if (active && active.tool !== "Rectangle") paint(visible, active, true);
    undo.disabled = cursor === 0;
    redo.disabled = cursor === strokes.length;
  }

  function publish() {
    send("drawing", {strokes: strokes.slice(), cursor, png: edits.toDataURL()});
  }

  function point(event) {
    const rect = canvas.getBoundingClientRect();
    return [(event.clientX - rect.left) * width / rect.width,
            (event.clientY - rect.top) * height / rect.height];
  }

  function extend(event) {
    const position = point(event);
    if (active.tool === "Rectangle") {
      active.points[1] = position;
      const [x, y, w, h] = bounds(active.points);
      Object.assign(rectangle.style, {left: `${x / width * 100}%`, top: `${y / height * 100}%`,
                                      width: `${w / width * 100}%`, height: `${h / height * 100}%`});
      return;
    }
    const last = active.points[active.points.length - 1];
    if (last[0] === position[0] && last[1] === position[1]) return;
    active.points.push(position);
    paint(visible, {...active, points: [last, position]}, true);
  }

  canvas.onpointerdown = event => {
    if (active || event.button !== 0) return;
    const start = point(event);
    active = {tool: options.tool, size: options.brush, points: [start], pointer: event.pointerId};
    canvas.setPointerCapture(event.pointerId);
    if (active.tool === "Rectangle") {
      extend(event);
      rectangle.hidden = false;
    } else {
      paint(visible, active, true);
    }
  };
  canvas.onpointermove = event => {
    if (active?.pointer === event.pointerId) extend(event);
  };
  canvas.onpointerup = event => {
    if (active?.pointer !== event.pointerId) return;
    extend(event);
    const {tool, size, points} = active;
    strokes.splice(cursor, strokes.length - cursor, {tool, size, points});
    cursor++;
    active = undefined;
    rectangle.hidden = true;
    render();
    publish();
  };
  canvas.onpointercancel = canvas.onlostpointercapture = event => {
    if (active?.pointer !== event.pointerId) return;
    active = undefined;
    rectangle.hidden = true;
    render();
  };
  undo.onclick = () => { if (cursor > 0) { cursor--; render(); publish(); } };
  redo.onclick = () => { if (cursor < strokes.length) { cursor++; render(); publish(); } };
  base.onload = render;

  return (next, setStateValue) => {
    if (options?.image !== next.image) image.src = next.image;
    const baseChanged = options?.base !== next.base;
    options = next;
    send = setStateValue;
    if (baseChanged) {
      base.src = next.base;
      render();
    }
  };
}

export default function({parentElement, data, setStateValue}) {
  const canvas = parentElement.querySelector("canvas");
  if (!editors.has(canvas)) editors.set(canvas, setup(parentElement, canvas, data));
  editors.get(canvas)(data, setStateValue);
}
