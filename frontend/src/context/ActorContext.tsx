import { createContext, useContext, useState, type ReactNode } from "react";
import { getStoredActorRole, setStoredActorRole } from "../api/client";
import type { ActorRole } from "../api/types";

interface ActorContextValue {
  role: ActorRole;
  setRole: (next: ActorRole) => void;
}

const ActorContext = createContext<ActorContextValue | null>(null);

export function ActorProvider({ children }: { children: ReactNode }) {
  const [role, setRoleState] = useState<ActorRole>(() => getStoredActorRole());

  const setRole = (next: ActorRole) => {
    setStoredActorRole(next);
    setRoleState(next);
  };

  return (
    <ActorContext.Provider value={{ role, setRole }}>
      {children}
    </ActorContext.Provider>
  );
}

export function useActor(): ActorContextValue {
  const ctx = useContext(ActorContext);
  if (!ctx) {
    throw new Error("useActor must be used within an ActorProvider");
  }
  return ctx;
}
