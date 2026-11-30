'use strict';

function formatMarketNumber(value, decimals = 2) {
  return new Intl.NumberFormat('es-PE', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(value);
}

function renderMarketChart(container, result, row, points) {
  const namespace = 'http://www.w3.org/2000/svg';
  const make = (name, attributes = {}) => {
    const node = document.createElementNS(namespace, name);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    return node;
  };
  const width = container.clientWidth || 700;
  const height = container.clientHeight || 285;
  const pad = {left: 67, right: 12, top: 18, bottom: 31};
  const label = `Cierres observados y predicciones de ${row.name} para ${result.name}`;
  const svg = make('svg', {
    viewBox: `0 0 ${width} ${height}`,
    role: 'img',
    'aria-label': label,
    preserveAspectRatio: 'none',
  });
  const title = make('title');
  const desc = make('desc');
  title.textContent = label;
  desc.textContent = `${points.length} sesiones de prueba. MAE ${formatMarketNumber(row.mae, result.decimals)} ${result.unit}.`;
  svg.append(title, desc);

  const values = points.flatMap(point => [point.actual, point[row.id]]);
  let low = Math.min(...values);
  let high = Math.max(...values);
  const margin = (high - low) * 0.12 || 1;
  low -= margin;
  high += margin;
  const x = index => pad.left + index / (points.length - 1) * (width - pad.left - pad.right);
  const y = value => pad.top + (high - value) / (high - low) * (height - pad.top - pad.bottom);

  for (let i = 0; i < 5; i++) {
    const value = low + (high - low) * i / 4;
    const yy = y(value);
    svg.append(make('line', {x1: pad.left, y1: yy, x2: width - pad.right, y2: yy, stroke: '#2b3b50'}));
    const tick = make('text', {x: pad.left - 10, y: yy + 4, 'text-anchor': 'end'});
    tick.textContent = formatMarketNumber(value, result.decimals);
    svg.append(tick);
  }
  const last = points.length - 1;
  for (const [index, anchor] of [[0, 'start'], [Math.floor(points.length / 2), 'middle'], [last, 'end']]) {
    const tick = make('text', {x: x(index), y: height - 7, 'text-anchor': anchor});
    tick.textContent = points[index].date;
    svg.append(tick);
  }
  for (const [key, color, dash] of [['actual', '#d6e0ed', ''], [row.id, '#8fd3ff', '6 4']]) {
    const path = points.map((point, index) => (
      `${index ? 'L' : 'M'}${x(index).toFixed(2)},${y(point[key]).toFixed(2)}`
    )).join(' ');
    svg.append(make('path', {
      d: path,
      fill: 'none',
      stroke: color,
      'stroke-width': 2,
      'stroke-dasharray': dash,
      'vector-effect': 'non-scaling-stroke',
    }));
  }
  container.replaceChildren(svg);
}
