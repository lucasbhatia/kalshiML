"use client";

import { useState } from "react";
import { AlertTriangle, Power, X } from "lucide-react";

interface KillSwitchProps {
  onActivate?: (reason: string) => void;
  onDeactivate?: () => void;
  isActive?: boolean;
}

export default function KillSwitch({
  onActivate,
  onDeactivate,
  isActive = false,
}: KillSwitchProps) {
  const [showModal, setShowModal] = useState(false);
  const [reason, setReason] = useState("");

  const handleActivate = () => {
    onActivate?.(reason || "Manual kill switch activation");
    setShowModal(false);
    setReason("");
  };

  return (
    <>
      {/* Kill Switch Button */}
      {isActive ? (
        <div className="card border-loss/30 bg-loss/5">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="p-2 bg-loss/20 rounded-lg">
                <AlertTriangle className="text-loss" size={24} />
              </div>
              <div>
                <p className="text-loss font-bold text-sm">
                  KILL SWITCH ACTIVE
                </p>
                <p className="text-xs text-gray-400">
                  All trading halted. No new positions will be opened.
                </p>
              </div>
            </div>
            <button
              onClick={onDeactivate}
              className="px-4 py-2 bg-surface-card border border-surface-border text-gray-300 text-sm font-medium rounded-lg hover:bg-surface-hover transition-colors"
            >
              Deactivate
            </button>
          </div>
        </div>
      ) : (
        <button
          onClick={() => setShowModal(true)}
          className="w-full py-4 bg-loss/10 border-2 border-dashed border-loss/30 rounded-xl text-loss font-bold text-lg hover:bg-loss/20 hover:border-loss/50 transition-all flex items-center justify-center gap-3 group"
        >
          <Power
            size={24}
            className="group-hover:animate-pulse"
          />
          EMERGENCY KILL SWITCH
        </button>
      )}

      {/* Confirmation Modal */}
      {showModal && (
        <div className="fixed inset-0 bg-black/70 z-50 flex items-center justify-center p-4">
          <div className="bg-surface-card border border-surface-border rounded-2xl p-6 max-w-md w-full shadow-2xl">
            <div className="flex items-center justify-between mb-4">
              <div className="flex items-center gap-2">
                <AlertTriangle className="text-loss" size={20} />
                <h3 className="text-lg font-bold text-white">
                  Confirm Kill Switch
                </h3>
              </div>
              <button
                onClick={() => setShowModal(false)}
                className="p-1 hover:bg-surface-hover rounded-lg transition-colors"
              >
                <X size={18} className="text-gray-400" />
              </button>
            </div>

            <p className="text-sm text-gray-400 mb-4">
              This will immediately halt all trading activity. No new positions
              will be opened and pending orders will be cancelled.
            </p>

            <div className="mb-4">
              <label className="text-xs text-gray-400 uppercase tracking-wider block mb-2">
                Reason (optional)
              </label>
              <input
                type="text"
                value={reason}
                onChange={(e) => setReason(e.target.value)}
                placeholder="e.g., Market volatility, system error..."
                className="w-full bg-surface-bg border border-surface-border rounded-lg px-3 py-2 text-sm text-white placeholder-gray-600 focus:outline-none focus:border-loss"
              />
            </div>

            <div className="flex gap-3">
              <button
                onClick={() => setShowModal(false)}
                className="flex-1 py-2.5 bg-surface-hover border border-surface-border text-gray-300 text-sm font-medium rounded-lg hover:bg-gray-700 transition-colors"
              >
                Cancel
              </button>
              <button
                onClick={handleActivate}
                className="flex-1 py-2.5 bg-loss text-white text-sm font-bold rounded-lg hover:bg-red-600 transition-colors"
              >
                ACTIVATE KILL SWITCH
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
