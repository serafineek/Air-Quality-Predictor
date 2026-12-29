import { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { toast } from 'react-toastify';
import { useAuth } from '../context/AuthContext';
import { apiError } from '../lib/air';
import '../styles/Auth.css';

function Register() {
  const [username, setUsername] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const { register } = useAuth();
  const navigate = useNavigate();

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');

    if (!username.trim() || !email.trim() || !password.trim()) {
      setError('Wypełnij wszystkie pola.');
      return;
    }
    if (username.trim().length < 3) {
      setError('Nazwa użytkownika musi mieć co najmniej 3 znaki.');
      return;
    }
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim())) {
      setError('Podaj poprawny adres e-mail.');
      return;
    }

    if (password.length < 8) {
      setError('Hasło musi mieć co najmniej 8 znaków.');
      return;
    }

    setSubmitting(true);
    try {
      await register(username.trim(), email.trim(), password);
      toast.success('Konto utworzone. Ustaw miasto i powiadomienia.');
      navigate('/profile');
    } catch (err) {
      setError(
        err.response?.data?.message ||
          apiError(err, 'Nie udało się utworzyć konta. Spróbuj ponownie.')
      );
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="page page-narrow auth">
      <h1>Utwórz konto</h1>
      <p className="lede">
        Konto pozwala zapisać domyślną miejscowość i włączyć codzienne powiadomienia e-mail z
        prognozą jakości powietrza.
      </p>

      <form className="stack" onSubmit={handleSubmit} noValidate>
        {error && (
          <p className="form-error" role="alert">
            {error}
          </p>
        )}

        <div className="field">
          <label htmlFor="username">Nazwa użytkownika</label>
          <input
            id="username"
            type="text"
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            disabled={submitting}
            autoComplete="username"
            autoFocus
          />
          <span className="field-hint">Od 3 do 100 znaków.</span>
        </div>

        <div className="field">
          <label htmlFor="email">Adres e-mail</label>
          <input
            id="email"
            type="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            disabled={submitting}
            autoComplete="email"
          />
        </div>

        <div className="field">
          <label htmlFor="password">Hasło</label>
          <input
            id="password"
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            disabled={submitting}
            autoComplete="new-password"
          />
          <span className="field-hint">Co najmniej 8 znaków (maks. 72 znaki).</span>
        </div>

        <button type="submit" className="btn" disabled={submitting}>
          {submitting ? 'Tworzenie konta…' : 'Utwórz konto'}
        </button>
      </form>

      <p className="auth-alt">
        Masz już konto? <Link to="/login">Zaloguj się</Link>
      </p>
    </div>
  );
}

export default Register;
