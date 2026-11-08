import { Link } from 'react-router-dom';
import { FiMoon, FiSun } from 'react-icons/fi';
import { useAuth } from '../context/AuthContext';
import { useTheme } from '../context/ThemeContext';
import Logo from './Logo';
import '../styles/Footer.css';

function Footer() {
  const { user, token } = useAuth();
  const { theme, toggleTheme } = useTheme();
  const loggedIn = Boolean(token && user);
  const dark = theme === 'dark';

  return (
    <footer className="app-footer">
      <div className="footer-inner">
        <div className="footer-top">
          <Link to="/" className="footer-brand" aria-label="AirQ, strona główna">
            <Logo size={46} />
            <span>
              <strong>AirQ</strong>
              <small>Prognoza jakości powietrza i smogu</small>
            </span>
          </Link>

          <nav className="footer-menu" aria-label="Menu w stopce">
            <Link to="/dashboard">Stan powietrza</Link>
            {loggedIn ? (
              <>
                <Link to="/statistics">Statystyki</Link>
                {user?.is_admin && (
                  <>
                    <Link to="/history">Historia</Link>
                    <Link to="/correlations">Korelacje</Link>
                    <Link to="/models">Modele</Link>
                    <Link to="/csv">Pliki CSV</Link>
                    <Link to="/analysis">Analiza</Link>
                  </>
                )}
                <Link to="/profile">Profil</Link>
              </>
            ) : (
              <>
                <Link to="/login">Logowanie</Link>
                <Link to="/register">Rejestracja</Link>
              </>
            )}
          </nav>
        </div>

        <p className="footer-author">Projekt na zajęcia ISI, Mateusz Serafin, 134969</p>

        <div className="footer-bottom">
          <p className="footer-credits">
            Dane: GIOŚ (pomiary PM2.5), Open-Meteo ERA5 (pogoda), CAMS (analiza zanieczyszczeń).
            Mapa: OpenStreetMap.
          </p>
          <button
            type="button"
            className="theme-switch"
            role="switch"
            aria-checked={dark}
            onClick={toggleTheme}
          >
            <span className="theme-switch-label">{dark ? 'Ciemny motyw' : 'Jasny motyw'}</span>
            <span className="theme-switch-track" aria-hidden="true">
              <FiSun />
              <FiMoon />
              <span className="theme-switch-thumb" />
            </span>
          </button>
        </div>
      </div>
    </footer>
  );
}

export default Footer;
