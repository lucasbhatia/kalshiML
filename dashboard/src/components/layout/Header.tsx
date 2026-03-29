"use client";

import { formatCurrency } from "@/lib/utils";
import { Wallet, Wifi, WifiOff, Power } from "lucide-react";
import { useState } from "react";

interface HeaderProps {
  bankroll?: number;
  connected?: boolean;
  onKillSwitch?: () => void;
}

export default function Header({
  bankroll = 100.0,
  connected = true,
  onKillSwitch,
}: HeaderProps) {
  const [killArmed, setKillArmed] = useState(false);

  return (
    <header className="h-14 bg-surface-card border-b border-surface-border flex items-center justify-between px-6">
      <div className="lg:hidden w-10" /> {/* Spacer for mobile menu button */}

      <div className="flex items-center gap-6">
        <div className="flex items-center gap-2 text-sm">
          <Wallet size={16} className="text-accent" />
          <span className="text-gray-400">Bankroll:</span>
          <span className="font-bold font-mono text-white">
            {formatCurrency(bankroll)}
          </span>
        </div>

        <div className="flex items-center gap-2 text-sm">
          {connected ? (
            <>
              <Wifi size={14} className="text-profit" />
              <span className="text-profit text-xs">Connected</span>
            </>
          ) : (
            <>
              <WifiOff size={14} className="text-loss" />
              <span className="text-loss text-xs">Disconnected</span>
            </>
          )}
        </div>
      </div>

      <div className="flex items-center gap-3">
        {killArmed ? (
          <div className="flex items-center gap-2">
            <span className="text-xs text-loss animate-pulse">Confirm?</span>
            <button
              onClick={() => {
                onKillSwitch?.();
                setKillArmed(false);
              }}
              className="px-3 py-1.5 bg-loss text-white text-xs font-bold rounded-lg hover:bg-red-600 transition-colors"
            >
              KILL
            </button>
            <button
              onClick={() => setKillArmed(false)}
              className="px-3 py-1.5 bg-surface-border text-gray-400 text-xs rounded-lg hover:bg-gray-700 transition-colors"
            >
              Cancel
            </button>
          </div>
        ) : (
          <button
            onClick={() => setKillArmed(true)}
            className="flex items-center gap-1.5 px-3 py-1.5 bg-loss/10 border border-loss/30 text-loss text-xs font-semibold rounded-lg hover:bg-loss/20 transition-colors"
          >
            <Power size={12} />
            Kill Switch
          </button>
        )}
      </div>
    </header>
  );
}
