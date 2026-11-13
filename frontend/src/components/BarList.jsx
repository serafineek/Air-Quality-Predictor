import '../styles/BarList.css';

// Poziome słupki 0–1 z etykietą i opisem wartości.
function BarList({ items }) {
  return (
    <ul className="bar-list">
      {items.map((item) => (
        <li key={item.key} className="bar-row">
          <span className="bar-label">{item.label}</span>
          <span className="bar-track">
            <span
              className="bar-fill"
              style={{
                width: `${Math.max(0, Math.min(1, item.value)) * 100}%`,
                background: item.color || 'var(--ink)',
              }}
            />
          </span>
          <span className="bar-value num">{item.display}</span>
        </li>
      ))}
    </ul>
  );
}

export default BarList;
