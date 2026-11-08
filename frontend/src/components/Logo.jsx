import logo from '../assets/logo.png';

// Znak marki: chmura smogu z wiatrem i pyłem.
function Logo({ size = 26 }) {
  return (
    <img
      src={logo}
      width={size}
      height={size}
      alt=""
      aria-hidden="true"
      style={{ display: 'block', objectFit: 'contain' }}
    />
  );
}

export default Logo;
