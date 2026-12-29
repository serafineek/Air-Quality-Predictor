import { useState } from 'react';
import { toast } from 'react-toastify';
import api from '../api/axios';
import { useAuth } from '../context/AuthContext';
import { apiError } from '../lib/air';

// Formularz zmiany hasła: wymaga podania obecnego hasła.
function PasswordForm() {
  const { setAccessToken } = useAuth();
  const [current, setCurrent] = useState('');
  const [next, setNext] = useState('');
  const [repeat, setRepeat] = useState('');
  const [error, setError] = useState('');
  const [saving, setSaving] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');
    if (next.length < 8) {
      setError('Nowe hasło musi mieć co najmniej 8 znaków.');
      return;
    }
    if (next !== repeat) {
      setError('Nowe hasła nie są takie same.');
      return;
    }
    setSaving(true);
    try {
      const { data } = await api.put('/user/password', {
        current_password: current,
        new_password: next,
      });
      if (data?.access_token) setAccessToken(data.access_token);
      setCurrent('');
      setNext('');
      setRepeat('');
      toast.success('Hasło zostało zmienione (poprzednie sesje wygasły).');
    } catch (err) {
      setError(apiError(err, 'Nie udało się zmienić hasła.'));
    } finally {
      setSaving(false);
    }
  };

  return (
    <form className="password-form" onSubmit={handleSubmit} noValidate>
      <div className="field">
        <label htmlFor="current-password">Obecne hasło</label>
        <input
          id="current-password"
          type="password"
          autoComplete="current-password"
          value={current}
          onChange={(e) => setCurrent(e.target.value)}
          required
        />
      </div>
      <div className="field">
        <label htmlFor="new-password">Nowe hasło</label>
        <input
          id="new-password"
          type="password"
          autoComplete="new-password"
          value={next}
          onChange={(e) => setNext(e.target.value)}
          required
        />
      </div>
      <div className="field">
        <label htmlFor="repeat-password">Powtórz nowe hasło</label>
        <input
          id="repeat-password"
          type="password"
          autoComplete="new-password"
          value={repeat}
          onChange={(e) => setRepeat(e.target.value)}
          required
        />
      </div>
      {error && (
        <p className="form-error" role="alert">
          {error}
        </p>
      )}
      <button type="submit" className="btn" disabled={saving || !current || !next || !repeat}>
        {saving ? 'Zapisuję…' : 'Zmień hasło'}
      </button>
    </form>
  );
}

export default PasswordForm;
