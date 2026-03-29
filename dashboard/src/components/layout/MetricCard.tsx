import { cn, pnlColor } from "@/lib/utils";
import { LucideIcon } from "lucide-react";

interface MetricCardProps {
  title: string;
  value: string;
  change?: string;
  changeValue?: number;
  icon: LucideIcon;
  iconColor?: string;
}

export default function MetricCard({
  title,
  value,
  change,
  changeValue = 0,
  icon: Icon,
  iconColor = "text-accent",
}: MetricCardProps) {
  return (
    <div className="card flex items-start justify-between">
      <div className="space-y-2">
        <p className="text-xs font-medium text-gray-400 uppercase tracking-wider">
          {title}
        </p>
        <p className="metric-value text-white">{value}</p>
        {change && (
          <p className={cn("text-xs font-mono", pnlColor(changeValue))}>
            {change}
          </p>
        )}
      </div>
      <div
        className={cn(
          "p-2.5 rounded-lg bg-surface-hover",
          iconColor
        )}
      >
        <Icon size={20} />
      </div>
    </div>
  );
}
