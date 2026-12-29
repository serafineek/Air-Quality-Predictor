import { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import { useAuth } from './AuthContext';

const FALLBACK = { name: 'Warszawa', latitude: 52.2297, longitude: 21.0122 };

const LocationContext = createContext(null);

/**
 * Aktywna lokalizacja współdzielona przez Dashboard, Modele i Analizę.
 * Domyślnie to miejscowość zapisana w profilu (lub Warszawa), ale można ją
 * tymczasowo zmienić bez zapisywania.
 */
export function LocationProvider({ children }) {
  const { user } = useAuth();
  const [override, setOverride] = useState(null);

  useEffect(() => {
    setOverride(null);
  }, [user?.id, user?.city, user?.city_latitude, user?.city_longitude]);

  const saved = useMemo(() => {
    if (!user?.city || user.city_latitude == null || user.city_longitude == null) return null;
    return { name: user.city, latitude: user.city_latitude, longitude: user.city_longitude };
  }, [user?.city, user?.city_latitude, user?.city_longitude]);

  const location = override ?? saved ?? FALLBACK;
  const isSaved =
    Boolean(saved) &&
    saved.latitude === location.latitude &&
    saved.longitude === location.longitude;

  const selectLocation = useCallback((city) => {
    setOverride({
      name: city.name,
      latitude: Number(city.latitude),
      longitude: Number(city.longitude),
    });
  }, []);

  const resetLocation = useCallback(() => setOverride(null), []);

  const value = useMemo(
    () => ({
      location,
      isSaved,
      hasSaved: Boolean(saved),
      isOverridden: Boolean(override),
      selectLocation,
      resetLocation,
    }),
    [location, isSaved, saved, override, selectLocation, resetLocation]
  );

  return <LocationContext.Provider value={value}>{children}</LocationContext.Provider>;
}

export function useActiveLocation() {
  const context = useContext(LocationContext);
  if (!context) {
    throw new Error('useActiveLocation must be used within a LocationProvider');
  }
  return context;
}
