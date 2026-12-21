import { useEffect, useRef, useState } from 'react';
import { Link, NavLink, useNavigate } from 'react-router-dom';
import { FiChevronDown } from 'react-icons/fi';
import { useAuth } from '../context/AuthContext';
import Logo from './Logo';
import '../styles/Navbar.css';

function UserMenu({ user, onLogout }) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef(null);

  useEffect(() => {
    if (!open) return undefined;
    const close = (e) => {
      if (e.type === 'keydown' && e.key !== 'Escape') return;
      if (e.type === 'mousedown' && rootRef.current?.contains(e.target)) return;
      setOpen(false);
    };
    document.addEventListener('mousedown', close);
    document.addEventListener('keydown', close);
    return () => {
      document.removeEventListener('mousedown', close);
      document.removeEventListener('keydown', close);
    };
  }, [open]);

  return (
    <div className="user-menu" ref={rootRef}>
      <button
        type="button"
        className="user-menu-trigger"
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
      >
        Profil
        <FiChevronDown aria-hidden="true" />
      </button>
      {open && (
        <div className="user-menu-panel" role="menu">
          <p className="user-menu-email" title={user.email}>
            {user.email}
          </p>
          <Link to="/profile" role="menuitem" onClick={() => setOpen(false)}>
            Profil i miejscowość
          </Link>
          <Link to="/profile#haslo" role="menuitem" onClick={() => setOpen(false)}>
            Zmień hasło
          </Link>
          <button type="button" role="menuitem" onClick={onLogout}>
            Wyloguj
          </button>
        </div>
      )}
    </div>
  );
}

function Navbar() {
  const { user, token, logout } = useAuth();
  const navigate = useNavigate();

  const handleLogout = () => {
    logout();
    navigate('/dashboard');
  };

  const loggedIn = Boolean(token && user);

  return (
    <header className="topbar">
      <div className="topbar-inner">
        <Link to="/" className="brand" aria-label="AirQ, strona główna">
          <Logo size={40} />
          <span>AirQ</span>
        </Link>

        <nav className="topnav" aria-label="Główna nawigacja">
          <NavLink to="/dashboard">Stan powietrza</NavLink>
          {loggedIn && <NavLink to="/statistics">Statystyki</NavLink>}
          {user?.is_admin && (
              <>
                <NavLink to="/history">Historia</NavLink>
                <NavLink to="/correlations">Korelacje</NavLink>
                <NavLink to="/models">Modele</NavLink>
                <NavLink to="/csv">Pliki CSV</NavLink>
                <NavLink to="/analysis">Analiza</NavLink>
              </>
          )}
        </nav>

        <div className="topbar-end">
          {loggedIn ? (
            <UserMenu user={user} onLogout={handleLogout} />
          ) : (
            <>
              <NavLink to="/login">Logowanie</NavLink>
              <Link to="/register" className="btn btn-small">
                Rejestracja
              </Link>
            </>
          )}
        </div>
      </div>
    </header>
  );
}

export default Navbar;
