import '../styles/LoadingSpinner.css';

function LoadingSpinner({ text = 'Ładowanie…', size = 22 }) {
  return (
    <div className="spinner-container" role="status">
      <span className="spinner" style={{ width: size, height: size }} />
      {text && <span className="spinner-text">{text}</span>}
    </div>
  );
}

export default LoadingSpinner;
