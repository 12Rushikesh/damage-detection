from discovery.cluster_unknowns import discover_new_damage


class IntelligenceAgent:

    def analyze_world(self):
        clusters = discover_new_damage()

        if not clusters:
            return {
                "new_damage_detected": False,
                "message": "No new damage patterns detected (insufficient data)"
            }

        suggestions = []
        for cluster_id, images in clusters.items():
            suggestions.append({
                "cluster_id": cluster_id,
                "samples": len(images),
                "action": "Human review required"
            })

        return {
            "new_damage_detected": True,
            "clusters": suggestions,
            "next_step": "Label & approve new damage class"
        }
